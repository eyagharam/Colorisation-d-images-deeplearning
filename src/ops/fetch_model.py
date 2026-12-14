"""Download a registry model (``name@alias``) as an export folder the API can serve.

Example, then deploy it with Docker Compose::

    python -m src.ops.fetch_model --name coco-colorizer-resnet18 --alias champion \
        --output models/export/registry_champion
    COLORIZER_EXPORT=registry_champion docker compose up -d
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from src.ops.console import utf8_console


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _without_credentials(uri):
    """Never write a token embedded in the tracking URI into exported metadata."""
    parts = urlsplit(uri)
    if not (parts.username or parts.password):
        return uri
    return urlunsplit(parts._replace(
        netloc=parts.hostname + (f':{parts.port}' if parts.port else '')))


def fetch(name, alias='champion', *, output, tracking_uri='sqlite:///mlflow.db'):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} is not empty; choose a new export folder')
    import mlflow
    import mlflow.onnx
    import onnx
    import onnxruntime as ort

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    if alias == 'champion' and version.tags.get('deployment_approved') != 'true':
        raise ValueError('The champion version has no recorded promotion decision')
    model = mlflow.onnx.load_model(f'models:/{name}@{alias}')
    onnx.checker.check_model(model)
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(version.run_id, 'evidence/metadata.json', tmp)
        meta = json.loads(Path(local).read_text(encoding='utf-8'))

    size = int(meta['image_size'])
    probe = np.linspace(-1, 1, size * size, dtype=np.float32).reshape(1, 1, size, size)
    output.mkdir(parents=True, exist_ok=True)
    onnx_path = output / 'colorizer.onnx'
    try:
        onnx.save_model(model, onnx_path)
        result = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider']).run(
            None, {'L': probe})[0]
        if result.shape != (1, 2, size, size) or not np.isfinite(result).all():
            raise ValueError('Registry model does not map L (1,1,H,W) to finite ab (1,2,H,W)')
        meta.update(
            onnx=str(onnx_path),
            model_version=f'{meta.get("model_version", name)}+registry-{name}-v{version.version}',
            artifacts=[{'name': onnx_path.name, 'sha256': _sha256(onnx_path),
                        'bytes': onnx_path.stat().st_size}],
            registry={'name': name, 'alias': alias, 'version': str(version.version),
                      'run_id': version.run_id, 'tracking_uri': _without_credentials(tracking_uri)})
        (output / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return {'output': str(output), 'model_version': meta['model_version'],
            'registered_version': str(version.version)}


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', required=True)
    parser.add_argument('--alias', default='champion')
    parser.add_argument('--output', required=True)
    parser.add_argument('--tracking-uri', default='sqlite:///mlflow.db')
    args = parser.parse_args()
    print(json.dumps(fetch(args.name, args.alias, output=args.output,
                           tracking_uri=args.tracking_uri), indent=2))


if __name__ == '__main__':
    main()
