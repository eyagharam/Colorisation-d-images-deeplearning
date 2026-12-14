"""Prefect orchestration: failing tasks are retried, then raise an alert (task and flow)."""
import json

import pytest

pytest.importorskip('prefect')

from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from src.orchestration import flows  # noqa: E402


@pytest.fixture(scope='module')
def prefect_server():
    with prefect_test_harness():
        yield


def test_alert_is_logged_and_webhook_errors_never_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(flows, 'ALERT_LOG', tmp_path / 'alerts.jsonl')
    monkeypatch.setenv('ALERT_WEBHOOK_URL', 'http://127.0.0.1:9/unreachable')
    event = flows.send_alert('API down', 'connection refused')
    assert 'webhook_error' in event
    logged = json.loads((tmp_path / 'alerts.jsonl').read_text(encoding='utf-8'))
    assert logged['title'] == 'API down' and logged['level'] == 'critical'


def test_stopped_api_is_retried_then_alerted(prefect_server, tmp_path, monkeypatch):
    monkeypatch.setattr(flows, 'ALERT_LOG', tmp_path / 'alerts.jsonl')
    monkeypatch.delenv('ALERT_WEBHOOK_URL', raising=False)
    monkeypatch.setattr(flows, 'API_URL', 'http://127.0.0.1:9')  # nothing listens there
    monkeypatch.setattr(flows, 'controler_api',
                        flows.controler_api.with_options(retries=2, retry_delay_seconds=0))
    state = flows.surveillance_production(return_state=True)
    assert state.is_failed()
    alerts = [json.loads(line) for line in
              (tmp_path / 'alerts.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [a['title'].split(' ')[0] for a in alerts] == ['Task', 'Flow']
    assert '6-controler-api-production' in alerts[0]['title']
