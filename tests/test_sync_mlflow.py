"""Isolated stores only: no training and no access to the production history."""
from unittest.mock import patch

import pytest

mlflow = pytest.importorskip('mlflow')
from src.ops.sync_mlflow import SYNC_RUN, SYNC_STATE, _copy_model_version, sync  # noqa: E402


@pytest.fixture
def stores(tmp_path):
    previous = mlflow.get_tracking_uri()
    source = 'sqlite:///' + (tmp_path / 'source.db').as_posix()
    target = 'sqlite:///' + (tmp_path / 'target.db').as_posix()
    src = mlflow.MlflowClient(tracking_uri=source)
    dst = mlflow.MlflowClient(tracking_uri=target)
    se = src.create_experiment('project', artifact_location=(tmp_path / 'source').as_uri())
    de = dst.create_experiment('project', artifact_location=(tmp_path / 'target').as_uri())
    run = src.create_run(se)
    rid = run.info.run_id
    src.log_param(rid, 'seed', '42')
    src.log_metric(rid, 'loss', .2, timestamp=100, step=1)
    src.log_metric(rid, 'loss', .1, timestamp=200, step=2)
    artifact = tmp_path / 'evidence.txt'
    artifact.write_text('preserved scientific evidence', encoding='utf-8')
    src.log_artifact(rid, str(artifact), 'nested')
    src.set_terminated(rid, 'FINISHED', end_time=300)
    yield source, target, src, dst, rid, de
    mlflow.set_tracking_uri(previous)


def copies(dst, experiment):
    from mlflow.entities import ViewType
    return dst.search_runs([experiment], run_view_type=ViewType.ALL)


@pytest.mark.parametrize('failure', ['artifact', 'termination', 'completion'])
def test_interruption_resumes_same_run_without_duplicate_metrics(stores, monkeypatch, failure):
    source, target, src, dst, rid, de = stores
    original = mlflow.MlflowClient
    monkeypatch.setattr(mlflow, 'MlflowClient',
                        lambda tracking_uri: src if tracking_uri == source else dst)
    method = {'artifact': 'log_artifact', 'termination': 'set_terminated',
              'completion': 'set_tag'}[failure]
    real = getattr(dst, method)

    def interrupt(*args, **kwargs):
        if failure != 'completion' or args[1:] == (SYNC_STATE, 'complete'):
            raise RuntimeError('simulated interruption')
        return real(*args, **kwargs)

    monkeypatch.setattr(dst, method, interrupt)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        sync(source, target)
    pending, = copies(dst, de)
    assert pending.data.tags[SYNC_STATE] == 'in_progress'
    assert pending.data.tags[SYNC_RUN] == rid
    monkeypatch.setattr(dst, method, real)
    result = sync(source, target)
    assert result['runs_copied'] == 1
    resumed, = copies(dst, de)
    assert resumed.info.run_id == pending.info.run_id
    assert resumed.info.status == 'FINISHED'
    assert resumed.data.tags[SYNC_STATE] == 'complete'
    assert len(dst.get_metric_history(resumed.info.run_id, 'loss')) == 2
    assert dst.list_artifacts(resumed.info.run_id, 'nested')[0].file_size == 29
    assert sync(source, target)['runs_skipped'] == 1
    assert mlflow.get_tracking_uri() != target
    monkeypatch.setattr(mlflow, 'MlflowClient', original)


@pytest.mark.parametrize('partial', [False, True])
def test_legacy_identity_tag_is_reconciled_in_place(stores, partial):
    source, target, src, dst, rid, de = stores
    old = dst.create_run(de, tags={SYNC_RUN: rid})
    tid = old.info.run_id
    dst.log_metric(tid, 'loss', .2, timestamp=100, step=1)
    if not partial:
        dst.log_metric(tid, 'loss', .1, timestamp=200, step=2)
    assert sync(source, target)['runs_copied'] == 1
    current, = copies(dst, de)
    assert current.info.run_id == tid
    assert current.data.params == {'seed': '42'}
    assert len(dst.get_metric_history(tid, 'loss')) == 2
    assert sync(source, target)['runs_skipped'] == 1


def test_missing_source_artifact_keeps_copy_pending(stores):
    source, target, src, dst, rid, de = stores
    with patch.object(mlflow.MlflowClient, 'download_artifacts',
                      side_effect=FileNotFoundError('source artifact unavailable')):
        with pytest.raises(FileNotFoundError):
            sync(source, target)
    pending, = copies(dst, de)
    assert pending.data.tags[SYNC_STATE] == 'in_progress'
    assert sync(source, target)['runs_copied'] == 1
    assert copies(dst, de)[0].info.run_id == pending.info.run_id


def test_exclusion_is_exact_and_repeatable(stores):
    source, target, src, dst, rid, de = stores
    assert sync(source, target, exclude_experiments=['project'])['runs_copied'] == 0
    assert not copies(dst, de)
    assert sync(source, target, exclude_experiments=['MLflow Demo'])['runs_copied'] == 1


def test_duplicate_identity_fails_without_creating_or_deleting_runs(stores):
    source, target, src, dst, rid, de = stores
    for _ in range(2):
        dst.create_run(de, tags={SYNC_RUN: rid})
    with pytest.raises(ValueError, match='multiple target runs'):
        sync(source, target)
    assert len(copies(dst, de)) == 2


def test_deleted_copy_requires_explicit_restore(stores):
    source, target, src, dst, rid, de = stores
    old = dst.create_run(de, tags={SYNC_RUN: rid})
    dst.delete_run(old.info.run_id)
    with pytest.raises(ValueError, match='deleted'):
        sync(source, target)
    assert len(copies(dst, de)) == 1


def test_registry_download_uses_source_tracking_and_registry(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    src, dst = MagicMock(), MagicMock()
    src.tracking_uri = 'https://source.example/tracking'
    src.get_model_version_download_uri.return_value = 'models:/source/1'
    version = SimpleNamespace(name='source', version='1', tags={}, description='evidence')
    with patch('mlflow.artifacts.download_artifacts', return_value=str(tmp_path)) as download:
        with patch('mlflow.register_model', return_value=SimpleNamespace(version='7')):
            assert _copy_model_version(src, dst, version, 'target-run') == '7'
    assert download.call_args.kwargs['tracking_uri'] == src.tracking_uri
    assert download.call_args.kwargs['registry_uri'] == src.tracking_uri
    dst.update_model_version.assert_called_once_with('source', '7', description='evidence')


def test_cli_repeated_exclusions(monkeypatch, capsys):
    from src.ops.sync_mlflow import main
    monkeypatch.setattr('sys.argv', ['sync', '--target', 'isolated', '--exclude-experiment',
                                    'MLflow Demo', '--exclude-experiment', 'Other'])
    with patch('src.ops.sync_mlflow.sync', return_value={}) as call:
        main()
    assert call.call_args.kwargs['exclude_experiments'] == ['MLflow Demo', 'Other']
    assert '{}' in capsys.readouterr().out
