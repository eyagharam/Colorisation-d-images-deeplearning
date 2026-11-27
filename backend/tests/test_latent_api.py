import io

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend.app.main import create_app


def test_learned_latent_interpolation_and_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'missing.onnx'))
    monkeypatch.delenv('LATENT_MODEL_PATH', raising=False)
    output = io.BytesIO(); Image.new('RGB', (64, 64)).save(output, format='PNG')
    png = output.getvalue()
    class LatentModel:
        latent_dim = 8
        model_version = 'experimental-test'
        def predict_bytes(self, contents, *, z):
            self.z = z
            return png, 1.0
    model = LatentModel()
    app = create_app()
    with TestClient(app) as client:
        files = {'file': ('test.png', png, 'image/png')}
        assert client.post('/predict', files=files, data={'latent_alpha': '0.5'}).status_code == 503
        app.state.latent_colorizer = model
        for alpha in (0, 0.5, 1):
            response = client.post('/predict', files=files, data={'latent_alpha': str(alpha)})
            assert response.status_code == 200
            assert response.json()['model_version'] == 'experimental-test'
            first = np.random.default_rng(17).standard_normal((1, 8))
            second = np.random.default_rng(42).standard_normal((1, 8))
            np.testing.assert_allclose(model.z, (1 - alpha) * first + alpha * second, rtol=1e-6)
        for invalid in ('-0.1', '1.1', 'nan', 'inf'):
            assert client.post('/predict', files=files, data={'latent_alpha': invalid}).status_code == 422
