"""Re-evaluate frozen models after the existing continuation, without retraining."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = Path('data/processed/manifests_reviewed_20261127')
OUTPUT = Path('reports/audit/reviewed_evaluation_20261127')
MODELS = {'unet': 'models/checkpoints/unet_coco128_full_best.pt',
          'pix2pix': 'models/checkpoints/pix2pix_coco128_full_best.pt',
          'resnet18': 'models/checkpoints/unet_resnet18_coco128_full_best.pt'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_reviewed():
    evidence = json.loads((MANIFESTS / 'summary.json').read_text(encoding='utf-8'))
    if evidence['review_sha256'] != sha('docs/REVUE_DOUBLONS_2026-11-27.json'):
        raise ValueError('Content review changed since filtered manifests were generated')
    for split, expected in evidence['manifest_sha256'].items():
        if sha(MANIFESTS / f'{split}.csv') != expected:
            raise ValueError('Filtered manifest changed: ' + split)
    if evidence['source_manifest_sha256']['train'] != evidence['manifest_sha256']['train']:
        raise ValueError('This protocol must preserve the original training manifest')
    return evidence


def safe_backup_overlap(phase, commands, available_bytes):
    if phase != 'backup_datasets' or available_bytes < 1500 * 2**20:
        return False
    transfers = 0
    for command in commands:
        if '-m' not in command:
            continue
        module = command[command.index('-m') + 1]
        if module == 'src.ops.finish_run':
            continue
        if (module != 'dvc' or 'push' not in command or
                'data/raw/coco2017/train2017.dvc' not in command or
                'data/raw/coco2017/val2017.dvc' not in command):
            return False
        transfers += 1
    return transfers > 0


def run(wait_pid, overlap_dataset_backup=False):
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    state = {'phase': 'waiting_previous_continuation', 'wait_pid': wait_pid,
             'worker_pid': os.getpid(), 'completed': []}
    def save():
        (OUTPUT / 'status.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
    save()
    keep_awake = None
    if os.name == 'nt':
        import ctypes
        keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
        keep_awake(0x80000001)
    try:
        try:
            process = psutil.Process(wait_pid)
            created = process.create_time()
        except psutil.NoSuchProcess:
            process = None
        while process is not None and process.is_running():
            try:
                if process.create_time() != created:
                    break
                if overlap_dataset_backup:
                    previous = json.loads(Path('reports/audit/full_resnet18_20261126/continuation/status.json').read_text())
                    commands = [p.cmdline() for p in process.children(recursive=True) if p.is_running()]
                    if safe_backup_overlap(previous.get('phase'), commands, psutil.virtual_memory().available):
                        state['overlaps_only_dataset_backup'] = True; save(); break
            except psutil.NoSuchProcess:
                break
            time.sleep(15)
        while psutil.virtual_memory().available < 1000 * 2**20:
            state['phase'] = 'waiting_available_memory'; save(); time.sleep(15)
        protocol = check_reviewed()
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   TORCH_HOME='F:/Colorisation_COCO/torch-cache', PYTHONUNBUFFERED='1')
        def stage(name, module, args):
            # Never contend for the repository's DVC locks with the first continuation.
            if module == 'dvc':
                while process is not None and process.is_running():
                    state['phase'] = 'waiting_previous_continuation_before_dvc'; save(); time.sleep(15)
            state['phase'] = name; save()
            command = [sys.executable, '-u', '-X', 'utf8', '-m', module, *args]
            with (OUTPUT / f'{name}.log').open('w', encoding='utf-8') as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            state['completed'].append(name); save()
        validation = {}
        for name, checkpoint in MODELS.items():
            output = OUTPUT / f'validation_{name}.json'
            stage('validation_' + name, 'src.models.evaluate', ['--checkpoint', checkpoint,
                  '--split', 'validation', '--manifest', str(MANIFESTS / 'validation.csv'),
                  '--output', str(output), '--no-figure'])
            validation[name] = json.loads(output.read_text(encoding='utf-8'))
            if validation[name]['n_images'] != protocol['counts']['validation']:
                raise ValueError('Reviewed validation count differs from the frozen protocol')
        comparison = OUTPUT / 'comparison512'
        stage('comparison512', 'src.models.compare_quality', ['--candidate', MODELS['resnet18'],
              '--manifest', str(MANIFESTS / 'validation.csv'), '--output', str(comparison),
              '--count', '512', '--gallery-count', '24', '--lpips-net', 'squeeze'])
        scores = json.loads((comparison / 'summary.json').read_text())['summary']
        wins = (validation['resnet18']['metrics']['mae_ab'] < validation['unet']['metrics']['mae_ab'] and
                scores['candidate']['lpips_squeeze_v0_1'] < scores['unet']['lpips_squeeze_v0_1'])
        selected = 'resnet18' if wins else 'unet'
        selection = {'selected': selected, 'checkpoint': MODELS[selected], 'checkpoint_sha256': sha(MODELS[selected]),
                     'criterion': 'Reviewed full-validation MAE and common512 LPIPS must both improve over U-Net',
                     'test_n_images': protocol['counts']['test'], 'test_manifest_sha256': protocol['manifest_sha256']['test'],
                     'review_sha256': protocol['review_sha256'],
                     'limitations': 'Post-hoc content filtering; original checkpoint selection used original validation. '
                                    'Filtered test, not the full official 5000-image benchmark; no test-score tuning.'}
        check_reviewed()
        (OUTPUT / 'selection_before_test.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
        for name, checkpoint in MODELS.items():
            check_reviewed()
            stage('test_' + name, 'src.models.evaluate', ['--checkpoint', checkpoint, '--split', 'test',
                  '--manifest', str(MANIFESTS / 'test.csv'), '--output', str(OUTPUT / f'test_{name}.json'),
                  '--lpips', '--lpips-net', 'squeeze', '--no-figure'])
        stage('fid_is2048', 'src.models.fid_comparison', ['--candidate', MODELS['resnet18'],
              '--manifest', str(MANIFESTS / 'validation.csv'), '--output', str(OUTPUT / 'fid2048'), '--count', '2048',
              '--weights', 'F:/Colorisation_COCO/torch-cache/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth'])
        export_dir = 'models/export/reviewed_selected_20261127'
        stage('export_reviewed', 'src.models.export_onnx', ['--checkpoint', MODELS[selected],
              '--output', export_dir + '/colorizer.onnx', '--validation-report', str(OUTPUT / f'validation_{selected}.json')])
        stage('dvc_reviewed_manifests', 'dvc', ['add', str(MANIFESTS)])
        stage('dvc_reviewed_export', 'dvc', ['add', export_dir])
        stage('backup_reviewed_artifacts', 'dvc', ['push', '-r', 'completion-backup', '-j', '2',
              str(MANIFESTS) + '.dvc', export_dir + '.dvc'])
        state['phase'] = 'log_reviewed_metrics'; save()
        import mlflow
        mlflow.set_tracking_uri('sqlite:///mlflow.db')
        mlflow.set_experiment('colorization_reviewed_evaluation')
        with mlflow.start_run(run_name='content-reviewed-validation-and-filtered-test') as logged:
            mlflow.log_params({'n_validation': protocol['counts']['validation'],
                              'n_test_filtered': protocol['counts']['test'], 'retrained': False,
                              'review_sha256': protocol['review_sha256'], 'selected': selected})
            for split in ('validation', 'test'):
                for name in MODELS:
                    file = OUTPUT / f'{split}_{name}.json'
                    data = json.loads(file.read_text(encoding='utf-8'))
                    mlflow.log_metrics({f'{split}_reviewed/{name}/{k}': v for k, v in data['metrics'].items()})
                    mlflow.log_artifact(str(file), 'reviewed_reports')
            for file, namespace in ((OUTPUT / 'selection_before_test.json', 'selection'),
                                    (MANIFESTS / 'summary.json', 'manifest_protocol'),
                                    (comparison / 'summary.json', 'comparison512'),
                                    (OUTPUT / 'fid2048/summary.json', 'fid2048')):
                mlflow.log_artifact(str(file), 'evidence/' + namespace)
            state['mlflow_evaluation_run_id'] = logged.info.run_id
        state['completed'].append('log_reviewed_metrics'); save()
        (OUTPUT / 'deployment.env').write_text('COLORIZER_EXPORT=reviewed_selected_20261127\n', encoding='utf-8')
        state.update(phase='reviewed_evaluation_finished', selected=selected,
                     next_action='Inspect gallery and use deployment.env for the reviewed model; no automatic promotion or Git push')
        save()
        with (OUTPUT / 'report.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-X', 'utf8', 'scripts/build_report.py'], cwd=ROOT,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    except Exception as exc:
        state.update(phase='failed', error=f'{type(exc).__name__}: {exc}'); save(); raise
    finally:
        if keep_awake is not None:
            keep_awake(0x80000000)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-pid', required=True, type=int)
    p.add_argument('--overlap-dataset-backup', action='store_true',
                   help='Opt in only after verifying data on C: and cache/backup on a separate F: disk')
    a = p.parse_args()
    run(a.wait_pid, a.overlap_dataset_backup)
