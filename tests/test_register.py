import json
from pathlib import Path

import pytest
import yaml

from src.ops.register import checksum, directory_checksum, read_evidence, register


@pytest.fixture
def evidence(tmp_path):
    checkpoint = tmp_path / 'best.pt'
    checkpoint.write_bytes(b'fixture-checkpoint')
    export_dir = tmp_path / 'export'
    export_dir.mkdir()
    onnx_path = export_dir / 'colorizer.onnx'
    onnx_path.write_bytes(b'fixture-onnx')
    metrics = {'psnr': 24.0, 'ssim': 0.9, 'delta_e00': 9.0, 'mae_ab': 0.07}
    report = tmp_path / 'validation.json'
    report.write_text(json.dumps({'checkpoint': str(checkpoint), 'split': 'validation',
                                 'n_images': 12, 'metrics': metrics}), encoding='utf-8')
    training = tmp_path / 'training.json'
    training.write_text(json.dumps({'checkpoint': str(checkpoint), 'mode': 'full',
                                    'model': 'unet', 'best_epoch': 7, 'validation': metrics,
                                    'run_id': 'training-run', 'n_train': 100, 'n_validation': 4}),
                        encoding='utf-8')
    metadata = {'checkpoint_sha256': checksum(checkpoint), 'onnx': str(onnx_path),
                'validation_report_sha256': checksum(report), 'validation': metrics,
                'validation_n_images': 12, 'model_name': 'unet', 'checkpoint_epoch': 7,
                'selection_validation': metrics, 'image_size': 4, 'model_version': 'test-unet',
                'validation_checkpoint_match': 'path_only_legacy_report',
                'artifacts': [{'name': onnx_path.name, 'sha256': checksum(onnx_path),
                               'bytes': onnx_path.stat().st_size}]}
    (export_dir / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    for target in [checkpoint, export_dir]:
        md5 = checksum(target, 'md5') if target.is_file() else directory_checksum(target)
        Path(str(target) + '.dvc').write_text(
            yaml.safe_dump({'outs': [{'path': target.name, 'md5': md5}]}), encoding='utf-8')
    return checkpoint, onnx_path, report, training


def test_evidence_is_stable_and_separates_validation_scopes(evidence):
    first = read_evidence(*evidence)
    second = read_evidence(*evidence)
    assert first[3] == second[3]
    assert first[0]['validation_n_images'] == 12
    assert first[1]['n_validation'] == 4
    assert first[2]['validation_checkpoint_match'] == 'path_only_legacy_report'


@pytest.mark.parametrize('index', [0, 1, 2, 3])
def test_changed_artifact_or_report_is_rejected(evidence, index):
    path = evidence[index]
    if index in (0, 1):
        path.write_bytes(b'changed')
    else:
        data = json.loads(path.read_text())
        data['split' if index == 2 else 'mode'] = 'test' if index == 2 else 'smoke'
        path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError):
        read_evidence(*evidence)


def test_wrong_dvc_checkpoint_is_rejected(evidence):
    pointer = Path(str(evidence[0]) + '.dvc')
    data = yaml.safe_load(pointer.read_text())
    data['outs'][0]['md5'] = 'wrong'
    pointer.write_text(yaml.safe_dump(data), encoding='utf-8')
    with pytest.raises(ValueError, match='DVC pointer'):
        read_evidence(*evidence)


def test_promotion_requires_a_separate_workflow():
    with pytest.raises(ValueError, match='promotion'):
        register('unused.pt', alias='champion', onnx_path='unused.onnx',
                 validation_report='unused.json', training_report='unused.json')


def test_modified_export_directory_is_rejected(evidence):
    (evidence[1].parent / 'unexpected.txt').write_text('not in DVC snapshot')
    with pytest.raises(ValueError, match='DVC pointer'):
        read_evidence(*evidence)


def test_registry_roundtrip_and_rerun_without_duplicate(evidence, tmp_path):
    mlflow = pytest.importorskip('mlflow')
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from onnx import TensorProto, helper

    checkpoint, onnx_path, report, training_path = evidence
    graph = helper.make_graph(
        [helper.make_node('Concat', ['L', 'L'], ['ab'], axis=1)], 'tiny-L-to-ab',
        [helper.make_tensor_value_info('L', TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info('ab', TensorProto.FLOAT, [1, 2, 4, 4])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=9)
    onnx.save(model, onnx_path)
    meta_path = onnx_path.parent / 'metadata.json'
    meta = json.loads(meta_path.read_text())
    meta['artifacts'][0].update(sha256=checksum(onnx_path), bytes=onnx_path.stat().st_size)
    meta_path.write_text(json.dumps(meta), encoding='utf-8')
    export_pointer = Path(str(onnx_path.parent) + '.dvc')
    export_pointer.write_text(yaml.safe_dump({'outs': [{
        'path': onnx_path.parent.name, 'md5': directory_checksum(onnx_path.parent)}]}), encoding='utf-8')
    previous_uri = mlflow.get_tracking_uri()
    uri = 'sqlite:///' + (tmp_path / 'mlflow.db').as_posix()
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment('training', artifact_location=(tmp_path / 'artifacts').as_uri())
    source = client.create_run(experiment_id)
    client.log_param(source.info.run_id, 'mode', 'full')
    client.log_metric(source.info.run_id, 'validation/mae_ab', 0.07, step=7)
    client.set_terminated(source.info.run_id)
    training = json.loads(training_path.read_text())
    training['run_id'] = source.info.run_id
    training_path.write_text(json.dumps(training), encoding='utf-8')
    # Keep the publication artifacts in the test directory too.
    client.create_experiment('colorization_registry', artifact_location=(tmp_path / 'registry').as_uri())
    try:
        first = register(checkpoint, onnx_path=onnx_path, validation_report=report,
                         training_report=training_path, tracking_uri=uri)
        second = register(checkpoint, onnx_path=onnx_path, validation_report=report,
                          training_report=training_path, tracking_uri=uri)
        assert first['version'] == second['version'] == '1'
        assert first['reused'] is False and second['reused'] is True
        alias = client.get_model_version_by_alias('coco-colorizer-unet', 'candidate')
        assert str(alias.version) == '1'
        assert alias.tags['production_ready'] == 'false'
        assert len(list(client.search_model_versions("name = 'coco-colorizer-unet'"))) == 1
        assert client.get_run(first['run_id']).info.status == 'FINISHED'
        assert client.get_run(source.info.run_id).info.status == 'FINISHED'
        assert 'champion' not in client.get_registered_model('coco-colorizer-unet').aliases
    finally:
        mlflow.set_tracking_uri(previous_uri)
        mlflow.set_experiment('Default')
