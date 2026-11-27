"""Read live local progress without importing model libraries or restarting jobs."""
import json
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'reports/audit/full_resnet18_20261126'
REVIEWED = ROOT / 'reports/audit/reviewed_evaluation_20261127'


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        return {'read_error': str(exc)}


def worker(pid, module):
    """Check command identity as well as PID, which Windows may reuse."""
    if not pid:
        return {'active': False}
    try:
        process = psutil.Process(pid)
        if module not in process.cmdline():
            matches = [p for p in process.children(recursive=True) if module in p.cmdline()]
            if not matches:
                return {'active': False, 'pid': pid, 'reason': 'PID no longer belongs to this job'}
            process = matches[0]
        rss = 0
        for member in [process, *process.children(recursive=True)]:
            try:
                rss += member.memory_info().rss
            except psutil.Error:
                pass
        return {'active': process.is_running(), 'pid': process.pid,
                'observed_tree_rss_mb': round(rss / 2**20, 1)}
    except psutil.Error as exc:
        return {'active': False, 'pid': pid, 'reason': type(exc).__name__}


def last_line(path):
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        lines = [line.strip() for line in stream.read().decode('utf-8', errors='replace').splitlines()
                 if line.strip()]
    return lines[-1] if lines else None


def main():
    value = {'observed_utc': datetime.now(timezone.utc).isoformat(),
             'available_ram_mb': round(psutil.virtual_memory().available / 2**20, 1)}
    launch = read_json(RUN / 'launch.json')
    if 'pid' in launch:
        value['training'] = worker(launch['pid'], 'src.models.train')
    continuation = RUN / 'continuation/status.json'
    if continuation.is_file():
        data = read_json(continuation)
        launcher = read_json(RUN / 'continuation_launch.json')
        value['continuation'] = {'phase_recorded': data.get('phase'),
                                 'completed': data.get('completed', []),
                                 'state_updated_utc': data.get('updated_utc'),
                                 **worker(launcher.get('pid'), 'src.ops.finish_run')}
        progress = last_line(RUN / 'continuation' / f"{data.get('phase', '')}.log")
        if progress:
            value['continuation']['last_log_line'] = progress
    if (REVIEWED / 'status.json').is_file():
        data = read_json(REVIEWED / 'status.json')
        phase = data.get('phase', '')
        value['reviewed_evaluation'] = {'phase_recorded': phase,
                                       'completed': data.get('completed', []),
                                       **worker(data.get('worker_pid'), 'src.ops.reviewed_evaluation')}
        if data.get('error'):
            value['reviewed_evaluation']['error'] = data['error']
        progress = last_line(REVIEWED / f'{phase}.log')
        if progress:
            value['reviewed_evaluation']['last_log_line'] = progress
    selection = REVIEWED / 'selection_before_test.json'
    if selection.is_file():
        data = read_json(selection)
        value['selection_before_test'] = {k: data.get(k) for k in
                                          ('selected', 'checkpoint_sha256', 'test_n_images')}
    delivery = ROOT / 'reports/audit/delivery_20261127/status.json'
    if delivery.is_file():
        data = read_json(delivery)
        value['delivery'] = {**data, **worker(data.get('worker_pid'), 'scripts/finalize_delivery.py')}
        docker = delivery.parent / 'docker.json'
        if docker.is_file():
            value['delivery']['docker'] = read_json(docker)
            value['delivery']['docker_status'] = value['delivery']['docker'].get('status')
        progress = last_line(delivery.parent / f"{data.get('phase', '')}.log")
        if progress:
            value['delivery']['last_log_line'] = progress
    recipe = ROOT / 'docs/evidence/recette_locale_20261127.json'
    if recipe.is_file():
        data = read_json(recipe)
        value['local_browser_recipe'] = {'status': data.get('status'),
                                          'checks': len(data.get('checks', {})),
                                          'finished_utc': data.get('finished_utc')}
    previous = value.get('continuation', {}).get('completed', [])
    reviewed_done = value.get('reviewed_evaluation', {}).get('phase_recorded') == 'reviewed_evaluation_finished'
    delivery_state = value.get('delivery', {})
    backups_done = (all(stage in previous for stage in ('backup_models', 'backup_datasets', 'backup_tracking'))
                    and 'backup_tracking_with_reviewed_metrics' in delivery_state.get('completed', []))
    docker_state = delivery_state.get('docker', {}).get('status', 'not_checked')
    if delivery_state.get('phase') == 'failed':
        docker_state = 'failed'
    value['summary'] = {'training_verified': 'verify_training_evidence' in previous,
                        'reviewed_evaluations_finished': reviewed_done,
                        'backups_finished': backups_done, 'docker_status': docker_state,
                        'automated_delivery_finished': (reviewed_done and backups_done and docker_state == 'running'
                                                        and delivery_state.get('phase') == 'automated_delivery_finished'),
                        'human_validation': ['physical webcam', 'visual acceptance'],
                        'git_push': 'requires user validation'}
    value['note'] = 'Recorded phases can be stale; active and RAM values are observed now. This command starts no jobs.'
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
