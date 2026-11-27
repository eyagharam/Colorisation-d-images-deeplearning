"""Publish an evidence-backed ONNX candidate, without production promotion."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from src.models.export_onnx import read_validation_report


def checksum(path, algorithm='sha256'):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def directory_checksum(path):
    """DVC directory digest over sorted relative paths and binary file MD5s."""
    path = Path(path)
    rows = [{'md5': checksum(file, 'md5'), 'relpath': file.relative_to(path).as_posix()}
            for file in path.rglob('*') if file.is_file()]
    rows.sort(key=lambda row: row['relpath'])
    return hashlib.md5(json.dumps(rows, sort_keys=True).encode()).hexdigest() + '.dir'


def read_evidence(checkpoint, onnx_path, validation_report, training_report):
    """Check local provenance before any MLflow write."""
    checkpoint, onnx_path = Path(checkpoint), Path(onnx_path)
    metadata_path = onnx_path.parent / 'metadata.json'
    meta = json.loads(metadata_path.read_text(encoding='utf-8'))
    sha = checksum(checkpoint)
    if meta.get('checkpoint_sha256') != sha:
        raise ValueError('Checkpoint does not match ONNX metadata')
    if Path(meta['onnx']).resolve() != onnx_path.resolve():
        raise ValueError('Metadata references another ONNX export')
    validation = read_validation_report(validation_report, checkpoint, sha)
    if meta.get('validation_report_sha256') != checksum(validation_report):
        raise ValueError('Validation report differs from export evidence')
    if (meta.get('validation') != validation['metrics'] or
            meta.get('validation_n_images') != validation['n_images']):
        raise ValueError('Export validation metrics or image count differ')
    artifacts = meta.get('artifacts', [])
    if onnx_path.name not in {item['name'] for item in artifacts}:
        raise ValueError('ONNX file is missing from artifact manifest')
    for item in artifacts:
        name = item['name']
        if Path(name).name != name:
            raise ValueError('Artifact names must be local filenames')
        path = onnx_path.parent / name
        if checksum(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError(f'Export artifact checksum or size mismatch: {name}')
    training = json.loads(Path(training_report).read_text(encoding='utf-8'))
    if (training.get('mode') != 'full' or training.get('model') != meta['model_name'] or
            training.get('best_epoch') != meta['checkpoint_epoch'] or
            Path(training.get('checkpoint', '')).resolve() != checkpoint.resolve() or
            training.get('validation') != meta['selection_validation'] or
            not training.get('run_id')):
        raise ValueError('Training report does not describe this full checkpoint')
    pointers = [Path(str(checkpoint) + '.dvc'), Path(str(onnx_path.parent) + '.dvc')]
    dvc = {}
    for pointer, target in zip(pointers, [checkpoint, onnx_path.parent]):
        outs = yaml.safe_load(pointer.read_text(encoding='utf-8'))['outs']
        if len(outs) != 1 or (pointer.parent / outs[0]['path']).resolve() != target.resolve():
            raise ValueError('DVC pointer references another artifact')
        actual = checksum(target, 'md5') if target.is_file() else directory_checksum(target)
        if outs[0]['md5'] != actual:
            raise ValueError('Artifact differs from its DVC pointer')
        dvc[str(pointer)] = {'md5': outs[0]['md5'], 'sha256': checksum(pointer)}
    evidence = {
        'checkpoint_sha256': sha, 'onnx_sha256': checksum(onnx_path),
        'metadata_sha256': checksum(metadata_path),
        'validation_report_sha256': checksum(validation_report),
        'training_report_sha256': checksum(training_report),
        'training_run_id': training['run_id'], 'dvc': dvc,
        'validation_checkpoint_match': meta['validation_checkpoint_match'],
        'validation_scope': 'internal_validation_fixed_preprocessing',
        'limitations': 'Desaturated outputs; LPIPS/FID and final test pending. Not production.',
    }
    identity = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    return meta, training, evidence, identity, pointers


def register(checkpoint, registered_name='coco-colorizer-unet', alias='candidate', *,
             onnx_path, validation_report, training_report, tracking_uri='sqlite:///mlflow.db'):
    if alias != 'candidate':
        raise ValueError('This command only publishes candidate; promotion is a separate decision')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', registered_name):
        raise ValueError('Model name must contain only letters, numbers, dots, dashes or underscores')
    meta, training, evidence, identity, pointers = read_evidence(
        checkpoint, onnx_path, validation_report, training_report)
    import mlflow
    import mlflow.onnx
    import onnx
    import onnxruntime as ort
    from mlflow.models import ModelSignature
    from mlflow.types.schema import Schema, TensorSpec

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    source_run = client.get_run(training['run_id'])
    if source_run.info.status != 'FINISHED' or source_run.data.params.get('mode') != 'full':
        raise ValueError('Source training run must be FINISHED and full')
    history = client.get_metric_history(training['run_id'], 'validation/mae_ab')
    if not any(item.step == meta['checkpoint_epoch'] and math.isclose(
            item.value, training['validation']['mae_ab'], rel_tol=1e-7) for item in history):
        raise ValueError('Training run does not contain the selected epoch metric')
    existing = list(client.search_model_versions(f"name = '{registered_name}'"))
    matching = [item for item in existing if item.tags.get('evidence_sha256') == identity]
    if matching:
        result = matching[0]
        return {'registered_name': registered_name, 'version': str(result.version),
                'model_uri': f'models:/{registered_name}/{result.version}',
                'run_id': result.run_id, 'reused': True}
    if existing and 'candidate' in client.get_registered_model(registered_name).aliases:
        raise ValueError('A different candidate already exists; review before replacing it')

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    size = int(meta['image_size'])
    sample = np.linspace(-1, 1, size * size, dtype=np.float32).reshape(1, 1, size, size)
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    expected = session.run(None, {'L': sample})[0]
    if expected.shape != (1, 2, size, size) or not np.isfinite(expected).all():
        raise ValueError('ONNX output must be finite ab with shape (1, 2, size, size)')
    signature = ModelSignature(
        inputs=Schema([TensorSpec(sample.dtype, sample.shape, name='L')]),
        outputs=Schema([TensorSpec(expected.dtype, expected.shape)]))
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True,
                           text=True, check=True)
    evidence.update(git_commit=git.stdout.strip(), git_dirty=bool(dirty.stdout.strip()),
                    registration_script_sha256=checksum(__file__))
    mlflow.set_experiment('colorization_registry')
    with mlflow.start_run(run_name=f'candidate-{meta["model_version"]}') as run:
        mlflow.set_tags({'publication_role': 'candidate', 'training_run_id': training['run_id'],
                         'git_commit': evidence['git_commit'], 'git_dirty': str(evidence['git_dirty']),
                         'checkpoint_sha256': evidence['checkpoint_sha256'],
                         'evidence_sha256': identity, 'production_ready': 'false'})
        mlflow.log_params({'architecture': meta['model_name'], 'image_size': size,
                           'checkpoint_epoch': meta['checkpoint_epoch'],
                           'n_train': training['n_train'],
                           'n_selection_validation': training['n_validation'],
                           'n_full_validation': meta['validation_n_images']})
        mlflow.log_metrics({f'validation_full/{k}': v for k, v in meta['validation'].items()})
        mlflow.log_metrics({f'selection_validation/{k}': v
                            for k, v in meta['selection_validation'].items()})
        mlflow.log_dict(evidence, 'evidence/provenance.json')
        mlflow.log_artifact(__file__, 'publication_code')
        for path in [validation_report, training_report, Path(onnx_path).parent / 'metadata.json']:
            mlflow.log_artifact(str(path), 'evidence')
        for pointer in pointers:
            mlflow.log_artifact(str(pointer), 'dvc')
        mlflow.log_artifact(str(checkpoint), 'checkpoints')
        info = mlflow.onnx.log_model(
            model, name='generator', signature=signature, input_example={'L': sample},
            onnx_execution_providers=['CPUExecutionProvider'],
            pip_requirements=[f'{pkg}=={version(pkg)}' for pkg in ['onnx', 'onnxruntime', 'numpy']],
            metadata={'contract': 'Normalized Lab L NCHW -> normalized ab NCHW; not RGB upload',
                      'checkpoint_sha256': evidence['checkpoint_sha256'], 'production_ready': False})
        restored = mlflow.onnx.load_model(info.model_uri)
        loaded = ort.InferenceSession(restored.SerializeToString(), providers=['CPUExecutionProvider'])
        np.testing.assert_allclose(loaded.run(None, {'L': sample})[0], expected, atol=1e-6, rtol=1e-5)
        result = mlflow.register_model(info.model_uri, registered_name, tags={
            'evidence_sha256': identity, 'role': 'candidate', 'production_ready': 'false',
            'checkpoint_sha256': evidence['checkpoint_sha256'],
            'training_run_id': training['run_id'], 'git_commit': evidence['git_commit']})
        client.update_model_version(registered_name, result.version, description=(
            f'U-Net ONNX epoch {meta["checkpoint_epoch"]}; '
            f'{meta["validation_n_images"]} internal validation images. '
            'L->ab tensors only. Desaturated output; no final test, LPIPS or FID. '
            'Candidate, not approved for production.'))
        client.set_registered_model_alias(registered_name, 'candidate', result.version)
    return {'registered_name': registered_name, 'version': str(result.version), 'alias': 'candidate',
            'model_uri': f'models:/{registered_name}@candidate', 'run_id': run.info.run_id,
            'training_run_id': training['run_id'], 'reused': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--validation-report', required=True)
    parser.add_argument('--training-report', required=True)
    parser.add_argument('--name', default='coco-colorizer-unet')
    parser.add_argument('--alias', default='candidate', choices=['candidate'])
    parser.add_argument('--tracking-uri', default='sqlite:///mlflow.db')
    args = parser.parse_args()
    print(json.dumps(register(
        args.checkpoint, args.name, args.alias, onnx_path=args.onnx,
        validation_report=args.validation_report, training_report=args.training_report,
        tracking_uri=args.tracking_uri), indent=2))


if __name__ == '__main__':
    main()
