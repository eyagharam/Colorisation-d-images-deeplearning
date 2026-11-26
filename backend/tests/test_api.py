import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import create_app

@pytest.fixture(autouse=True)
def force_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.onnx"))

def test_health_reports_absent_model():
    app=create_app()
    with TestClient(app) as client:
        payload=client.get('/health').json()
        assert payload['model_ready'] is False
        assert payload['status'] == 'model_unavailable'


def test_predict_requires_model():
    app=create_app()
    with TestClient(app) as client:
        img=Image.new('RGB',(64,64),(20,40,80));buf=io.BytesIO();img.save(buf,format='PNG')
        response=client.post('/predict', files={'file':('test.png',buf.getvalue(),'image/png')})
        assert response.status_code == 503


def test_predict_invalid_mime():
    app=create_app()
    with TestClient(app) as client:
        resp=client.post('/predict',files={'file':('test.txt',b'hello','text/plain')})
        assert resp.status_code == 400


def test_browser_can_read_server_latency():
    image = io.BytesIO()
    Image.new('RGB', (64, 64)).save(image, format='PNG')
    png = image.getvalue()

    class ReadyColorizer:
        def predict_bytes(self, raw):
            assert raw == png
            return png, 12.345

    app = create_app()
    with TestClient(app) as client:
        app.state.colorizer = ReadyColorizer()
        response = client.post(
            '/predict/visualize',
            headers={'Origin': 'http://localhost:5173'},
            files={'file': ('test.png', png, 'image/png')},
        )
        assert response.status_code == 200
        assert response.content == png
        assert response.headers['access-control-allow-origin'] == 'http://localhost:5173'
        exposed = response.headers['access-control-expose-headers'].lower().split(', ')
        assert 'x-inference-latency-ms' in exposed
        assert float(response.headers['x-inference-latency-ms']) == 12.345


def test_predict_reports_actual_output_dimensions():
    image = io.BytesIO()
    Image.new('RGB', (321, 181)).save(image, format='PNG')
    png = image.getvalue()

    class ReadyColorizer:
        size = 128
        model_version = 'test-version'

        def predict_bytes(self, raw):
            return png, 1.0

    app = create_app()
    with TestClient(app) as client:
        app.state.colorizer = ReadyColorizer()
        response = client.post('/predict', files={'file': ('test.png', png, 'image/png')})
        assert response.status_code == 200
        payload = response.json()
        assert (payload['width'], payload['height']) == (321, 181)
