import sqlite3

import pytest

from src.ops.backup_tracking import backup


def test_database_and_artifact_backup_is_restorable_and_non_destructive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with sqlite3.connect('mlflow.db') as db:
        db.execute('CREATE TABLE evidence(value TEXT)'); db.execute("INSERT INTO evidence VALUES ('saved')")
    artifacts = tmp_path / 'mlruns'; artifacts.mkdir(); (artifacts / 'model.txt').write_text('model')
    result = backup(tmp_path / 'backup')
    with sqlite3.connect(tmp_path / 'backup/mlflow.db') as db:
        assert db.execute('SELECT value FROM evidence').fetchone() == ('saved',)
    assert (tmp_path / 'backup/mlruns/model.txt').read_text() == 'model'
    assert len(result['files']) == 2
    with pytest.raises(FileExistsError):
        backup(tmp_path / 'backup')
    assert (artifacts / 'model.txt').exists()
