import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'absent.onnx'))
    monkeypatch.setenv('MONITOR_LOG', str(tmp_path / 'events.jsonl'))
    monkeypatch.setenv('REFERENCE_STATS_PATH', str(tmp_path / 'none.json'))


def sample(text, name, **labels):
    """Value of one Prometheus sample in the exposition text, or None."""
    # prometheus_client writes labels sorted by name.
    wanted = ','.join(f'{key}="{value}"' for key, value in sorted(labels.items()))
    prefix = f'{name}{{{wanted}}} ' if labels else f'{name} '
    for line in text.splitlines():
        if line.startswith(prefix):
            return float(line[len(prefix):])
    return None


def test_metrics_endpoint_reports_model_state_and_request_counts():
    app = create_app()
    with TestClient(app) as client:
        before = client.get('/metrics').text
        assert sample(before, 'colorizer_model_ready') == 0.0
        count = sample(before, 'colorizer_http_requests_total',
                       method='GET', route='/health', status='200') or 0.0
        client.get('/health')
        client.get('/health')
        after = client.get('/metrics')
        assert after.status_code == 200
        assert after.headers['content-type'].startswith('text/plain')
        assert sample(after.text, 'colorizer_http_requests_total',
                      method='GET', route='/health', status='200') == count + 2


def test_failed_and_successful_predictions_are_counted_separately():
    image = io.BytesIO()
    Image.new('RGB', (64, 64)).save(image, format='PNG')
    png = image.getvalue()

    class ReadyColorizer:
        size = 128
        model_version = 'metrics-test-version'

        def predict_bytes(self, raw):
            from backend.app.monitoring import record_prediction
            record_prediction(4.0, 0.5, 0.1)
            return png, 4.0

    app = create_app()
    with TestClient(app) as client:
        refused = client.post('/predict', files={'file': ('a.txt', b'x', 'text/plain')})
        assert refused.status_code == 400
        app.state.colorizer = ReadyColorizer()
        assert client.post('/predict', files={'file': ('a.png', png, 'image/png')}).status_code == 200
        text = client.get('/metrics').text
    assert sample(text, 'colorizer_http_requests_total',
                  method='POST', route='/predict', status='400') >= 1
    assert sample(text, 'colorizer_predictions_total',
                  model_version='metrics-test-version', latent='false') == 1
    assert sample(text, 'colorizer_model_ready') == 1.0
    assert sample(text, 'colorizer_input_brightness_mean') == 0.5
    # Fewer than 50 requests: drift is reported as unknown, never as "no drift".
    assert sample(text, 'colorizer_brightness_drift_alert') == -1.0
    # No user content is ever exported as a label.
    assert 'a.png' not in text
