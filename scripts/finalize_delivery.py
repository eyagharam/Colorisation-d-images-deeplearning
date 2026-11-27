"""Finish delivery after reviewed evaluation; never retrain, commit or push Git."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / 'reports/audit/reviewed_evaluation_20261127'
OUTPUT = ROOT / 'reports/audit/delivery_20261127'


def stop_recipe_server(pid_file, expected):
    """PID reuse must never terminate an unrelated user application."""
    if not pid_file.exists():
        return
    try:
        process = psutil.Process(int(pid_file.read_text().strip()))
        if expected not in process.cmdline():
            return
        children = process.children(recursive=True)
        process.terminate()
        for child in children:
            child.terminate()
        psutil.wait_procs([process, *children], timeout=10)
    except psutil.NoSuchProcess:
        pass


def finish(low_memory_docker=False):
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    state_file = OUTPUT / 'status.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {'completed': []}
    if 'error' in state:
        state['previous_attempt_error'] = state.pop('error')
    state['worker_pid'] = os.getpid()

    def save(phase, **details):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
        temporary = state_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temporary.replace(state_file)

    def stage(name, args, env=None):
        if name in state['completed']:
            return
        save(name)
        with (OUTPUT / f'{name}.log').open('w', encoding='utf-8') as log:
            subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        state['completed'].append(name)
        save(name)

    try:
        save('waiting_reviewed_evaluation')
        while True:
            reviewed = json.loads((REVIEWED / 'status.json').read_text(encoding='utf-8'))
            if reviewed['phase'] == 'reviewed_evaluation_finished':
                break
            if reviewed['phase'] == 'failed':
                raise RuntimeError('Reviewed evaluation failed: ' + reviewed.get('error', 'inspect logs'))
            process = psutil.Process(reviewed['worker_pid'])
            if 'src.ops.reviewed_evaluation' not in process.cmdline():
                raise RuntimeError('Reviewed worker PID no longer belongs to this job')
            time.sleep(15)
        # The first snapshot precedes the reviewed MLflow run. Capture its new
        # database and artifacts too, without overwriting the previous backup.
        stage('backup_tracking_with_reviewed_metrics', [sys.executable, '-X', 'utf8', '-m',
              'src.ops.backup_tracking', '--target', 'F:/Colorisation_COCO/tracking-backup-reviewed-' +
              reviewed['mlflow_evaluation_run_id']])
        selection = json.loads((REVIEWED / 'selection_before_test.json').read_text())
        metadata = json.loads((ROOT / 'models/export/reviewed_selected_20261127/metadata.json').read_text())
        if selection['checkpoint_sha256'] != metadata['checkpoint_sha256']:
            raise ValueError('Selected checkpoint and deployment export differ')
        save('preparing_docker', model_version=metadata['model_version'])
        # Stop only servers started by this recipe, with matching command identity.
        local = ROOT / 'reports/audit/local_release_20261127'
        for filename, expected in [('api.pid', 'backend.app.main:app'),
                                   ('ui.pid', 'node_modules/vite/bin/vite.js')]:
            pid_file = local / filename
            stop_recipe_server(pid_file, expected)
        env = os.environ.copy()
        env['COLORIZER_EXPORT'] = 'reviewed_selected_20261127'
        env['LATENT_MODEL_PATH'] = '/app/models/export/latent_resnet18_pilot/colorizer.onnx'
        docker_args = [sys.executable, '-X', 'utf8', '-m', 'src.ops.docker_release',
                       '--authorized', '--output', str(OUTPUT / 'docker.json')]
        if low_memory_docker:
            docker_args.append('--low-memory')
        stage('docker_selected_model', docker_args, env)
        docker = json.loads((OUTPUT / 'docker.json').read_text())
        if docker['status'] == 'running' and docker['health']['model_version'] != metadata['model_version']:
            raise ValueError('Docker is serving a different model from the frozen selection')
        if docker['status'] != 'running':
            state['completed'].remove('docker_selected_model')
        if 'report' in state['completed']:
            state['completed'].remove('report')
        stage('report', [sys.executable, '-X', 'utf8', 'scripts/build_report.py'])
        save('automated_delivery_finished' if docker['status'] == 'running' else 'needs_docker_resources',
             docker_status=docker['status'], manual_webcam_and_visual_acceptance='pending',
             git_push='not_performed_requires_user_validation')
    except Exception as exc:
        save('failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--low-memory-docker', action='store_true')
    args = parser.parse_args()
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        finish(args.low_memory_docker)
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
