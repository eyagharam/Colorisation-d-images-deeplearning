import json

import pytest

from src.ops import finish_run


def test_missing_training_report_blocks_continuation(tmp_path, monkeypatch):
    monkeypatch.setattr(finish_run, 'ROOT', tmp_path)
    monkeypatch.setattr(finish_run, 'REPORT', tmp_path / 'absent.json')
    monkeypatch.setattr(finish_run.psutil, 'Process', lambda pid: (_ for _ in ()).throw(finish_run.psutil.NoSuchProcess(pid)))
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(finish_run.subprocess, 'run', lambda *a, **kw: calls.append(a))
    with pytest.raises(RuntimeError, match='without its report'):
        finish_run.finish(123456789, tmp_path / 'progress')
    assert calls == []
    status = json.loads((tmp_path / 'progress/status.json').read_text())
    assert status['phase'] == 'failed'


@pytest.mark.parametrize('near_candidates', [0, 1])
@pytest.mark.parametrize('cached_audit', [False, True])
def test_sequential_plan_freezes_selection_and_gates_test(tmp_path, monkeypatch, near_candidates, cached_audit):
    import sqlite3
    import subprocess
    monkeypatch.setattr(finish_run, 'ROOT', tmp_path)
    report = tmp_path / 'reports/metrics/full.json'
    monkeypatch.setattr(finish_run, 'REPORT', report)
    monkeypatch.setattr(finish_run.psutil, 'Process', lambda pid: (_ for _ in ()).throw(finish_run.psutil.NoSuchProcess(pid)))
    monkeypatch.chdir(tmp_path)
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'run_id': 'finished-run', 'mode': 'full', 'n_train': 106458, 'best_epoch': 3}))
    checkpoint = tmp_path / finish_run.CHECKPOINT
    checkpoint.parent.mkdir(parents=True); checkpoint.write_bytes(b'frozen-checkpoint')
    (report.parent / 'unet_coco128_full_validation_complete.json').write_text(json.dumps({'metrics': {'mae_ab': 0.07}}))
    with sqlite3.connect('mlflow.db') as db:
        db.execute('CREATE TABLE runs(run_uuid TEXT,status TEXT)')
        db.execute("INSERT INTO runs VALUES ('finished-run','FINISHED')")
    if cached_audit:
        import hashlib
        hashes = {}
        for split in ('train', 'validation', 'test'):
            manifest = tmp_path / f'data/processed/manifests/{split}.csv'
            manifest.parent.mkdir(parents=True, exist_ok=True); manifest.write_text(split)
            hashes[split] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        audit_path = tmp_path / 'reports/audit/duplicates_complete/summary.json'
        audit_path.parent.mkdir(parents=True)
        audit_path.write_text(json.dumps({'manifest_sha256': hashes,
            'counts': {'train': 106458, 'validation': 11829, 'test': 5000},
            'errors': [], 'cross_split_exact': {}, 'near_candidate_count': near_candidates}))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        module = command[command.index('-m') + 1] if '-m' in command else 'report'
        def emit(path, data):
            path = tmp_path / path; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
        if module == 'src.data.duplicates':
            emit('reports/audit/duplicates_complete/summary.json', {
                'errors': [], 'cross_split_exact': {}, 'near_candidate_count': near_candidates})
        elif module == 'src.models.evaluate' and command[command.index('--split') + 1] == 'validation':
            emit(command[command.index('--output') + 1], {'metrics': {'mae_ab': 0.06}})
        elif module == 'src.models.compare_quality':
            emit(command[command.index('--output') + 1] + '/summary.json', {'summary': {
                'candidate': {'lpips_squeeze_v0_1': 0.14}, 'unet': {'lpips_squeeze_v0_1': 0.16}}})
        elif module == 'src.ops.docker_release':
            emit('reports/audit/docker_release.json', {'status': 'blocked'})
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(finish_run.subprocess, 'run', run)
    status = finish_run.finish(123456789, tmp_path / 'progress')
    final_tests = [cmd for cmd in calls if '--split' in cmd and cmd[cmd.index('--split') + 1] == 'test']
    assert len(final_tests) == (0 if near_candidates else 3)
    assert any('src.data.duplicates' in cmd for cmd in calls) is (not cached_audit)
    selection = json.loads((tmp_path / 'progress/selection_frozen_before_test.json').read_text())
    assert selection['selected'] == finish_run.CHECKPOINT
    assert status['phase'] == ('needs_duplicate_review_before_final_test' if near_candidates else 'needs_docker_recipe')
    assert not any('git' in cmd or 'docker push' in ' '.join(cmd) for cmd in calls)
