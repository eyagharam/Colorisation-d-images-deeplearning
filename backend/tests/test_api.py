import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import create_app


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
