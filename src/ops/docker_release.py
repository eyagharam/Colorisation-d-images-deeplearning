"""Authorized local Docker build/recipe after Python jobs; no image publication."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import psutil


def reviewed_compute_active():
    path = Path('reports/audit/reviewed_evaluation_20261127/status.json')
    if not path.exists():
        return False
    try:
        status = json.loads(path.read_text(encoding='utf-8'))
        pid = status.get('worker_pid')
        if not pid or not psutil.pid_exists(pid):
            return False
        process = psutil.Process(pid)
        if 'src.ops.reviewed_evaluation' not in process.cmdline():
            return False
        return status.get('phase', '').startswith(('validation_', 'test_', 'comparison', 'fid_', 'export_'))
    except (OSError, ValueError, psutil.Error):
        return False


def startup_memory_block(available_bytes, swap_free_bytes, low_memory=False):
    available_mb = available_bytes / 2**20
    if available_mb >= 2300:
        return None
    if low_memory and available_mb >= 1200 and swap_free_bytes >= 2048 * 2**20:
        return None
    return {'reason': 'Insufficient RAM for Docker Desktop startup',
            'available_ram_mb': available_mb, 'swap_free_mb': swap_free_bytes / 2**20,
            'low_memory_mode': low_memory,
            'required': '2300 MiB RAM, or explicit low-memory mode with 1200 MiB RAM and 2048 MiB free swap'}


def release(output, authorized=False, low_memory=False):
    if not authorized:
        raise PermissionError('Docker downloads/start require explicit authorization')
    while reviewed_compute_active():
        print('Waiting for reviewed model computation before Docker startup', flush=True)
        time.sleep(15)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def result(status, **details):
        value = {'status': status, **details}
        output.write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value, indent=2), flush=True)
        return value
    if shutil.which('docker') is None:
        return result('blocked', reason='Docker CLI missing; no system installation attempted')
    def ready():
        try:
            return subprocess.run(['docker', 'info'], capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired:
            return False
    if not ready():
        blocked = startup_memory_block(psutil.virtual_memory().available, psutil.swap_memory().free, low_memory)
        if blocked:
            return result('blocked', **blocked)
        desktop = Path(os.getenv('ProgramFiles', 'C:/Program Files')) / 'Docker/Docker/Docker Desktop.exe'
        if os.name != 'nt' or not desktop.is_file():
            return result('blocked', reason='Start the Docker engine manually; no system installation attempted')
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        result('starting_engine', low_memory_mode=low_memory)
        subprocess.Popen([str(desktop)], startupinfo=startup)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and not ready():
            time.sleep(5)
        if not ready():
            return result('blocked', reason='Docker engine not ready after 120 seconds')
    subprocess.run(['docker', 'compose', 'config', '--quiet'], check=True)
    # Sequential builds keep only one dependency resolver/compiler active.
    for service in ('backend', 'frontend', 'mlflow'):
        result('building', service=service, low_memory_mode=low_memory)
        subprocess.run(['docker', 'compose', '--profile', 'tracking', 'build', service], check=True)
    # Do not stop an existing user server or take its port.
    for port in (8000, 3000):
        with socket.socket() as connection:
            if connection.connect_ex(('127.0.0.1', port)) == 0:
                return result('built_runtime_blocked', reason=f'Port {port} already in use; existing process preserved')
    result('starting_containers', low_memory_mode=low_memory)
    subprocess.run(['docker', 'compose', 'up', '-d', '--wait'], check=True)
    import urllib.request
    health = json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=10))
    if not health['model_ready']:
        raise RuntimeError('Docker API started but model unavailable')
    from PIL import Image
    import base64
    import io
    image = io.BytesIO(); Image.new('L', (161, 97), 110).save(image, format='PNG')
    boundary = 'ColorizerLocalSmokeBoundary'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + image.getvalue() + f'\r\n--{boundary}--\r\n'.encode()
    checks = {}
    for endpoint in ('/predict', '/predict/visualize'):
        request = urllib.request.Request('http://127.0.0.1:8000' + endpoint, data=body,
                    headers={'Content-Type': 'multipart/form-data; boundary=' + boundary})
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
            if endpoint == '/predict':
                payload = json.loads(data)
                assert (payload['width'], payload['height']) == (161, 97)
                png = base64.b64decode(payload['image_png_base64'])
            else:
                assert float(response.headers['X-Inference-Latency-Ms']) >= 0
                png = data
            assert Image.open(io.BytesIO(png)).size == (161, 97)
            checks[endpoint] = 'passed'
    metadata = json.load(urllib.request.urlopen('http://127.0.0.1:8000/model/metadata', timeout=10))
    assert metadata['model_ready']
    html = urllib.request.urlopen('http://127.0.0.1:3000', timeout=10).read().decode()
    assert 'id="root"' in html
    result('running', health=health, endpoint_checks=checks, metadata=metadata, ui='http://127.0.0.1:3000',
           limitation='Webcam permission and visual quality require human review; no Git/image push performed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--authorized', action='store_true')
    p.add_argument('--low-memory', action='store_true',
                   help='After computation ends: allow startup with >=1200 MiB RAM and >=2048 MiB free swap')
    a = p.parse_args()
    release(a.output, a.authorized, a.low_memory)
