from unittest.mock import Mock

import scripts.finalize_delivery as delivery


def test_reused_pid_keeps_unrelated_user_server_running(tmp_path, monkeypatch):
    pid_file = tmp_path / 'api.pid'
    pid_file.write_text('123')
    unrelated = Mock()
    unrelated.cmdline.return_value = ['python', '-m', 'other_user_application']
    monkeypatch.setattr(delivery.psutil, 'Process', lambda pid: unrelated)
    delivery.stop_recipe_server(pid_file, 'backend.app.main:app')
    unrelated.terminate.assert_not_called()
    unrelated.children.assert_not_called()


def test_only_identified_recipe_server_and_its_children_are_stopped(tmp_path, monkeypatch):
    pid_file = tmp_path / 'api.pid'
    pid_file.write_text('123')
    server, child = Mock(), Mock()
    server.cmdline.return_value = ['python', '-m', 'uvicorn', 'backend.app.main:app']
    server.children.return_value = [child]
    monkeypatch.setattr(delivery.psutil, 'Process', lambda pid: server)
    wait = Mock()
    monkeypatch.setattr(delivery.psutil, 'wait_procs', wait)
    delivery.stop_recipe_server(pid_file, 'backend.app.main:app')
    server.terminate.assert_called_once()
    child.terminate.assert_called_once()
    wait.assert_called_once_with([server, child], timeout=10)
