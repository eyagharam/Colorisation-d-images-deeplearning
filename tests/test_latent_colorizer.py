import pytest
import torch

from src.models.architecture import UNetGenerator
from src.models.latent_colorizer import LatentColorizer


def test_vae_base_frozen_latent_receives_gradients_and_interpolates():
    torch.set_num_threads(1); torch.manual_seed(42)
    model = LatentColorizer(UNetGenerator(2)).train()
    before = {k: v.clone() for k, v in model.base.state_dict().items()}
    lightness, target = torch.randn(2, 1, 64, 64), torch.randn(2, 2, 64, 64) * 0.1
    baseline = model.base(lightness)
    mu, logvar = model.encode(lightness, target, baseline)
    z = mu + torch.randn_like(mu) * (logvar * 0.5).exp()
    output = model.decode(lightness, baseline, z)
    loss = (output - target).abs().mean() + 0.001 * (mu.square() + logvar.exp() - logvar - 1).mean()
    loss.backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.posterior.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.base.state_dict().items())
    model.eval()
    with torch.no_grad():
        first = model(lightness[:1], torch.zeros(1, 8))
        second = model(lightness[:1], torch.ones(1, 8))
        middle = model(lightness[:1], torch.full((1, 8), 0.5))
    assert first.shape == (1, 2, 64, 64)
    assert (first - second).abs().mean() > 0
    assert torch.isfinite(middle).all()
    assert middle.min() >= -1 and middle.max() <= 1


def test_untrained_latent_export_refused(tmp_path, monkeypatch):
    from src.models import latent_colorizer
    monkeypatch.setattr(latent_colorizer, 'load_latent', lambda _: (None, {
        'initial_trainable_sha256': 'same', 'trained_trainable_sha256': 'same',
        'validation': {'prior_sample_mean_abs_ab_difference': 0.1}}))
    with pytest.raises(ValueError, match='No demonstrated'):
        latent_colorizer.export_latent('unused.pt', tmp_path / 'fresh/colorizer.onnx')


def test_trained_vae_onnx_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    pytest.importorskip('mlflow')
    import csv
    import io
    from PIL import Image
    from backend.app.inference import ONNXColorizer
    from src.models.latent_colorizer import export_latent, train_latent
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MONITOR_LOG', str(tmp_path / 'monitor.jsonl'))
    manifests = tmp_path / 'data/processed/manifests'; manifests.mkdir(parents=True)
    paths = []
    for index, color in enumerate(((200, 40, 50), (40, 190, 60))):
        path = tmp_path / f'{index}.png'; Image.new('RGB', (64, 64), color).save(path); paths.append(path)
    for split in ('train', 'validation'):
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['image_path']); writer.writerows([str(p)] for p in paths)
    base = tmp_path / 'base.pt'
    torch.save({'generator': UNetGenerator(2).state_dict(), 'base_channels': 2,
                'image_size': 64, 'model': 'unet', 'epoch': 1}, base)
    checkpoint = tmp_path / 'latent.pt'
    result = train_latent(base, checkpoint, epochs=1, train_limit=2, validation_limit=2)
    assert result['initial_trainable_sha256'] != result['trained_trainable_sha256']
    metadata = export_latent(checkpoint, tmp_path / 'export/colorizer.onnx')
    assert metadata['max_abs_error'] < 1e-4
    colorizer = ONNXColorizer(tmp_path / 'export/colorizer.onnx')
    raw = io.BytesIO(); Image.new('L', (90, 70), 120).save(raw, format='PNG')
    zero, _ = colorizer.predict_bytes(raw.getvalue(), z=torch.zeros(1, 8).numpy())
    one, _ = colorizer.predict_bytes(raw.getvalue(), z=torch.ones(1, 8).numpy())
    assert zero != one
    assert Image.open(io.BytesIO(zero)).size == (90, 70)
