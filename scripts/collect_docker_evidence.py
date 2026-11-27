"""Record built image identities and test MLflow in an isolated disposable container."""
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def docker(*args):
    return subprocess.check_output(['docker', *args], cwd=ROOT, text=True).strip()


def collect():
    images = json.loads(docker('image', 'inspect', 'colorisation_coco-backend:latest',
                              'colorisation_coco-frontend:latest', 'colorisation_coco-mlflow:latest'))
    evidence = {'observed_utc': datetime.now(timezone.utc).isoformat(),
                'images': [{key: image[key] for key in ('Id', 'RepoTags', 'Created', 'Os', 'Architecture', 'Size')}
                           for image in images],
                'mlflow_fixture_note': 'Temporary isolated database; does not import or replace Windows tracking.'}
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    name = 'colorisation-mlflow-recipe-' + uuid.uuid4().hex[:12]
    container = None
    try:
        container = docker('run', '--detach', '--rm', '--name', name, '--publish', f'127.0.0.1:{port}:5000',
                           '--entrypoint', 'mlflow', 'colorisation_coco-mlflow:latest', 'server',
                           '--backend-store-uri', 'sqlite:////tmp/tracking-smoke.db', '--host', '0.0.0.0',
                           '--port', '5000', '--workers', '1', '--allowed-hosts', 'localhost:*,127.0.0.1:*')
        base = f'http://127.0.0.1:{port}'
        deadline = time.monotonic() + 120
        while True:
            try:
                with urllib.request.urlopen(base + '/health', timeout=3) as response:
                    assert response.status == 200
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Temporary MLflow container did not become healthy')
                time.sleep(1)
        print('MLflow image health passed', flush=True)

        def request(endpoint, body=None):
            data = json.dumps(body).encode() if body is not None else None
            query = urllib.request.Request(base + endpoint, data=data,
                                           headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(query, timeout=10) as response:
                return json.load(response)

        experiment = request('/api/2.0/mlflow/experiments/create', {'name': 'docker-recipe-fixture'})
        assert experiment['experiment_id']
        request('/api/2.0/mlflow/registered-models/create', {'name': 'docker-recipe-colorizer-fixture'})
        registry = request('/api/2.0/mlflow/registered-models/get?name=docker-recipe-colorizer-fixture')
        assert registry['registered_model']['name'] == 'docker-recipe-colorizer-fixture'
        evidence['mlflow_container_checks'] = {'health': 'passed', 'tracking_experiment_create': 'passed',
                                                'registry_create_and_read': 'passed'}
        evidence['status'] = 'passed'
        print('MLflow image tracking and Registry passed', flush=True)
    except Exception as error:
        evidence.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if container:
            # Only the uniquely named container created above is removed by --rm.
            subprocess.run(['docker', 'stop', container], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        target = ROOT / 'docs/evidence/docker_images_20261127.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    return evidence


if __name__ == '__main__':
    print(json.dumps(collect(), indent=2))
