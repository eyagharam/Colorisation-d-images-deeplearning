import json
from backend.app.monitoring import record_prediction


def test_monitoring_logs_only_statistics(tmp_path,monkeypatch):
    dest=tmp_path/'events.jsonl'
    monkeypatch.setenv('MONITOR_LOG',str(dest))
    monkeypatch.setenv('REFERENCE_STATS_PATH',str(tmp_path/'none.json'))
    event=record_prediction(15.3,0.45,0.12)
    assert event['rolling_brightness_drift_alert'] is None
    record=json.loads(dest.read_text().strip())
    assert record['latency_ms']==15.3
    assert not any(k in record for k in ['image','filename','user_id','path'])
