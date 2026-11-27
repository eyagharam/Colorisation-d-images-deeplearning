"""Sequential post-training work, with progress and no concurrent heavy jobs.

Wait for the explicitly authorized full run. Do not train, push Git, promote an
application model, or fabricate results. Test evaluation requires a frozen choice
and a clean cross-split exact-duplicate audit.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/metrics/unet_resnet18_coco128_full.json'
CHECKPOINT = 'models/checkpoints/unet_resnet18_coco128_full_best.pt'
WEIGHTS = 'F:/Colorisation_COCO/torch-cache/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finish(pid, output):
    os.chdir(ROOT)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        'training_pid': pid, 'completed': [], 'peak_training_tree_rss_mb': 0}
    if status['training_pid'] != pid:
        raise ValueError('This progress directory belongs to another training process')

    def save():
        status['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temporary.replace(status_path)

    # Reversible execution request; the display may sleep, the calculation must not.
    keep_awake = None
    if os.name == 'nt':
        import ctypes
        keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
        status['automatic_sleep_inhibited'] = bool(keep_awake(0x80000001))
    try:
        try:
            process = psutil.Process(pid)
            started = process.create_time()
        except psutil.NoSuchProcess:
            process = None
        status['phase'] = 'waiting_training'; save()
        while process is not None and process.is_running():
            try:
                if process.create_time() != started:
                    break
                tree = [process, *process.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in tree if p.is_running()) / 2**20
                status['training_tree_rss_mb'] = round(rss, 1)
                status['peak_training_tree_rss_mb'] = max(status['peak_training_tree_rss_mb'], round(rss, 1))
                status['available_ram_mb'] = round(psutil.virtual_memory().available / 2**20, 1)
                save()
            except psutil.NoSuchProcess:
                break
            time.sleep(15)
        if not REPORT.is_file():
            raise RuntimeError('Training exited without its report; inspect training stderr, no continuation launched')
        training = json.loads(REPORT.read_text(encoding='utf-8'))
        with sqlite3.connect('file:mlflow.db?mode=ro', uri=True) as db:
            row = db.execute('SELECT status FROM runs WHERE run_uuid=?', (training['run_id'],)).fetchone()
        if row != ('FINISHED',) or training['mode'] != 'full' or training['n_train'] != 106458:
            raise ValueError('Full training evidence is incomplete or has unexpected sample count')
        identity = {'run_id': training['run_id'], 'checkpoint_sha256': digest(CHECKPOINT)}
        if 'identity' in status and status['identity'] != identity:
            raise ValueError('Training artifacts changed during continuation')
        status['identity'] = identity; save()
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   TORCH_HOME='F:/Colorisation_COCO/torch-cache', PYTHONUNBUFFERED='1')

        def stage(name, module, arguments):
            if name in status['completed']:
                return
            status['phase'] = name; save()
            command = [sys.executable, '-u', '-X', 'utf8', '-m', module, *arguments]
            with (output / f'{name}.log').open('a', encoding='utf-8') as log:
                log.write('\nCOMMAND: ' + json.dumps(command) + '\n'); log.flush()
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            status['completed'].append(name); save()

        audit_dir = 'reports/audit/duplicates_complete'
        stage('verify_training_evidence', 'src.ops.verify_training', ['--report', str(REPORT)])
        audit_report = Path(audit_dir, 'summary.json')
        if audit_report.exists() and 'duplicate_audit' not in status['completed']:
            existing = json.loads(audit_report.read_text(encoding='utf-8'))
            expected = {name: digest(f'data/processed/manifests/{name}.csv')
                        for name in ('train', 'validation', 'test')}
            if (existing.get('manifest_sha256') != expected or
                    existing.get('counts') != {'train': 106458, 'validation': 11829, 'test': 5000}):
                raise ValueError('Existing duplicate audit does not match the full dataset manifests')
            status['completed'].append('duplicate_audit'); save()
        stage('duplicate_audit', 'src.data.duplicates', ['--output', audit_dir])
        validation = 'reports/metrics/unet_resnet18_coco128_full_validation_complete.json'
        stage('validation_complete', 'src.models.evaluate', ['--checkpoint', CHECKPOINT,
              '--split', 'validation', '--output', validation, '--no-figure'])
        comparison = 'reports/audit/resnet18_full_validation512'
        stage('perceptual_validation512', 'src.models.compare_quality', ['--candidate', CHECKPOINT,
              '--output', comparison, '--count', '512', '--gallery-count', '24', '--lpips-net', 'squeeze'])
        export_dir = f'models/export/unet_resnet18_coco128_epoch{training["best_epoch"]}'
        stage('export', 'src.models.export_onnx', ['--checkpoint', CHECKPOINT, '--output',
              export_dir + '/colorizer.onnx', '--validation-report', validation])
        stage('inference_benchmark', 'src.ops.benchmark_inference', ['--model', export_dir + '/colorizer.onnx',
              '--output', 'reports/metrics/resnet18_full_service_benchmark.json'])
        stage('dvc_checkpoint', 'dvc', ['add', CHECKPOINT])
        stage('dvc_export', 'dvc', ['add', export_dir])
        stage('registry_candidate', 'src.ops.register', ['--checkpoint', CHECKPOINT,
              '--onnx', export_dir + '/colorizer.onnx', '--validation-report', validation,
              '--training-report', str(REPORT), '--name', 'coco-colorizer-resnet18'])
        # Fixed, bounded ablations, before any test metrics are accessed.
        stage('random_encoder_ablation', 'src.models.train', ['--config',
              'configs/unet_resnet18_random_neutral_frozen_pilot.yaml'])
        stage('random_encoder_comparison', 'src.models.compare_quality', ['--unet',
              'models/checkpoints/unet_resnet18_random_neutral_frozen_pilot_best.pt', '--candidate',
              'models/checkpoints/unet_resnet18_neutral_frozen_pilot_best.pt', '--output',
              'reports/audit/resnet18_pretrained_vs_random512', '--count', '512',
              '--gallery-count', '8', '--lpips-net', 'squeeze'])
        stage('gan_spectral_ablation', 'src.models.train', ['--config',
              'configs/pix2pix_warmstart_spectral_pilot.yaml'])
        stage('gan_spectral_comparison', 'src.models.compare_quality', ['--pix2pix',
              'models/checkpoints/pix2pix_warmstart_pilot_best.pt', '--candidate',
              'models/checkpoints/pix2pix_warmstart_spectral_pilot_best.pt', '--output',
              'reports/audit/pix2pix_spectral_vs_control512', '--count', '512',
              '--gallery-count', '8', '--lpips-net', 'squeeze'])
        stage('latent_cvae_train', 'src.models.latent_colorizer', ['train', '--base-checkpoint',
              CHECKPOINT, '--checkpoint', 'models/checkpoints/latent_resnet18_pilot.pt', '--epochs', '5'])
        latent_export = 'models/export/latent_resnet18_pilot/colorizer.onnx'
        try:
            stage('latent_cvae_export', 'src.models.latent_colorizer', ['export', '--checkpoint',
                  'models/checkpoints/latent_resnet18_pilot.pt', '--output', latent_export])
        except subprocess.CalledProcessError:
            status['latent_unavailable'] = 'Export gate failed; inspect latent_cvae_export.log; UI disabled'
            save()
        if 'latent_cvae_export' in status['completed']:
            env['LATENT_MODEL_PATH'] = '/app/' + latent_export
            stage('dvc_latent_checkpoint', 'dvc', ['add', 'models/checkpoints/latent_resnet18_pilot.pt'])
            stage('dvc_latent_export', 'dvc', ['add', 'models/export/latent_resnet18_pilot'])
        stage('fid_validation2048', 'src.models.fid_comparison', ['--candidate', CHECKPOINT,
              '--output', 'reports/audit/resnet18_full_fid2048', '--weights', WEIGHTS, '--count', '2048'])
        duplicates = json.loads(Path(audit_dir, 'summary.json').read_text(encoding='utf-8'))
        needs_review = (duplicates['errors'] or any(duplicates['cross_split_exact'].values()) or
                        duplicates['near_candidate_count'] > 0)
        scores = json.loads(Path(comparison, 'summary.json').read_text(encoding='utf-8'))['summary']
        full_scores = json.loads(Path(validation).read_text(encoding='utf-8'))['metrics']
        baseline = json.loads(Path('reports/metrics/unet_coco128_full_validation_complete.json').read_text(encoding='utf-8'))
        candidate_wins = (full_scores['mae_ab'] < baseline['metrics']['mae_ab'] and
                          scores['candidate']['lpips_squeeze_v0_1'] < scores['unet']['lpips_squeeze_v0_1'])
        selection = {'selected': CHECKPOINT if candidate_wins else 'models/checkpoints/unet_coco128_full_best.pt',
                     'criterion': 'Candidate must beat U-Net full-validation MAE AND common512 LPIPS-SqueezeNet',
                     'validation_sha256': digest(validation), 'comparison_sha256': digest(Path(comparison, 'summary.json')),
                     'test_policy': 'Selection frozen before official val2017 evaluation; no retuning against test'}
        selection['checkpoint_sha256'] = digest(selection['selected'])
        selection_path = output / 'selection_frozen_before_test.json'
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise ValueError('Frozen selection differs; final test will not be repeated')
        selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
        for name, checkpoint in ([] if needs_review else [('unet', 'models/checkpoints/unet_coco128_full_best.pt'),
                                 ('pix2pix', 'models/checkpoints/pix2pix_coco128_full_best.pt'),
                                 ('resnet18', CHECKPOINT)]):
            stage(f'final_test_{name}', 'src.models.evaluate', ['--checkpoint', checkpoint, '--split', 'test',
                  '--lpips', '--lpips-net', 'squeeze', '--no-figure', '--output', f'reports/metrics/final_test_{name}.json'])
        # This destination is a separate directory on F:, not an off-site backup.
        stage('backup_remote_config', 'dvc', ['remote', 'add', '--local', 'completion-backup',
              'F:/Colorisation_COCO/dvc-backup'])
        pointers = [CHECKPOINT + '.dvc', export_dir + '.dvc',
                    'models/checkpoints/unet_coco128_full_best.pt.dvc',
                    'models/checkpoints/pix2pix_coco128_full_best.pt.dvc',
                    'models/export/unet_coco128_epoch7.dvc']
        if 'latent_cvae_export' in status['completed']:
            pointers += ['models/checkpoints/latent_resnet18_pilot.pt.dvc',
                         'models/export/latent_resnet18_pilot.dvc']
        stage('backup_models', 'dvc', ['push', '-r', 'completion-backup', '-j', '2', *pointers])
        stage('backup_datasets', 'dvc', ['push', '-r', 'completion-backup', '-j', '2',
              'data/raw/coco2017/train2017.dvc', 'data/raw/coco2017/val2017.dvc'])
        stage('backup_tracking', 'src.ops.backup_tracking', ['--target',
              'F:/Colorisation_COCO/tracking-backup-' + training['run_id']])
        stage('docker_build_and_recipe', 'src.ops.docker_release', ['--authorized',
              '--output', 'reports/audit/docker_release.json'])
        docker = json.loads(Path('reports/audit/docker_release.json').read_text(encoding='utf-8'))
        status['docker_status'] = docker['status']
        status['manual_browser_webcam_review'] = 'pending'
        status['phase'] = ('needs_duplicate_review_before_final_test' if needs_review else
                           'finished' if docker['status'] == 'running' else 'needs_docker_recipe')
        if needs_review:
            status['reason'] = 'Exact or near cross-split candidates, or unreadable files; review required before final test'
        save()
        command = [sys.executable, '-X', 'utf8', 'scripts/build_report.py']
        with (output / 'report.log').open('a', encoding='utf-8') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return status
    except Exception as exc:
        status.update(phase='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise
    finally:
        if keep_awake is not None:
            keep_awake(0x80000000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-pid', required=True, type=int)
    p.add_argument('--output', default='reports/audit/full_resnet18_20261126/continuation')
    a = p.parse_args()
    print(json.dumps(finish(a.wait_pid, a.output), indent=2))


if __name__ == '__main__':
    main()
