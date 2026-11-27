from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.color import normalized_lab_to_rgb
from src.models.architecture import build_generator
from src.models.train import load_generator
from src.ops.encoder_weights import FILENAME, prepare, verify_weights


@pytest.fixture(autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        yield
    torch.set_num_threads(threads)


def test_encoder_preparation_is_opt_in_and_rejects_corrupted_cache(tmp_path, monkeypatch):
    def forbid_download(*args, **kwargs):
        pytest.fail('Unexpected network access')
    monkeypatch.setattr('src.ops.encoder_weights.download_resumable', forbid_download)
    result = prepare(tmp_path / 'cache')
    assert result['available'] is False and not (tmp_path / 'cache').exists()
    target = tmp_path / FILENAME
    target.write_bytes(b'corrupted user file')
    with pytest.raises(ValueError, match='checksum'):
        verify_weights(target)
    with pytest.raises(ValueError, match='checksum'):
        prepare(tmp_path, download=True)
    assert target.read_bytes() == b'corrupted user file'


def test_encoder_normalization_matches_lab_reference_and_has_finite_gradients():
    pytest.importorskip('torchvision')
    from src.models.resnet_colorizer import lightness_to_encoder_rgb
    l = torch.linspace(-1, 1, 257).reshape(1, 1, 1, 257).requires_grad_()
    normalized = lightness_to_encoder_rgb(l)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    actual = ((normalized * std) + mean)[0].detach().permute(1, 2, 0).numpy()
    expected = normalized_lab_to_rgb(l[0].detach().numpy(), np.zeros((2, 1, 257), dtype=np.float32))
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    normalized.sum().backward()
    assert torch.isfinite(l.grad).all()


@pytest.mark.parametrize('freeze', [True, False])
def test_encoder_freeze_includes_batchnorm_but_decoder_learns(freeze):
    pytest.importorskip('torchvision')
    from src.models.resnet_colorizer import ResNet18Colorizer
    model = ResNet18Colorizer(base_channels=2, freeze_encoder=freeze).train()
    before = model.encoder.bn1.running_mean.clone()
    output = model(torch.linspace(-1, 1, 2 * 64 * 96).reshape(2, 1, 64, 96))
    assert output.shape == (2, 2, 64, 96)
    assert output.min() >= -1 and output.max() <= 1
    output.square().mean().backward()
    assert model.encoder.training is (not freeze)
    if freeze:
        assert torch.equal(before, model.encoder.bn1.running_mean)
        assert all(param.grad is None for param in model.encoder.parameters())
    else:
        assert not torch.equal(before, model.encoder.bn1.running_mean)
        assert model.encoder.conv1.weight.grad is not None
    assert model.final[0].weight.grad is not None
    assert torch.isfinite(model.final[0].weight.grad).all()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before_step = model.final[0].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before_step, model.final[0].weight)


def test_complete_checkpoint_loads_without_original_encoder_cache(tmp_path, monkeypatch):
    pytest.importorskip('torchvision')
    from src.models.resnet_colorizer import ResNet18Colorizer
    model = ResNet18Colorizer(base_channels=2).eval()
    cfg = {'base_channels': 2, 'image_size': 64, 'model': 'unet',
           'generator_arch': 'resnet18_unet', 'freeze_encoder': True,
           'pretrained_encoder': True, 'encoder_weights': str(tmp_path / 'missing.pth'),
           'output_init': 'neutral'}
    checkpoint = tmp_path / 'best.pt'
    torch.save(dict(cfg, generator=model.state_dict(), epoch=1), checkpoint)
    def forbid_load(*args, **kwargs):
        pytest.fail('Complete checkpoint must not reload ImageNet weights')
    monkeypatch.setattr('src.models.resnet_colorizer.verify_weights', forbid_load)
    loaded, metadata = load_generator(checkpoint)
    sample = torch.zeros(1, 1, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(sample), model(sample), rtol=0, atol=0)
    assert metadata['generator_arch'] == cfg['generator_arch']
    assert loaded.freeze_encoder
    with pytest.raises(FileNotFoundError, match='Encoder weights missing'):
        # Restore verification for a NEW training initialization.
        monkeypatch.undo()
        build_generator(cfg, initialize_pretrained=True)


def test_cached_encoder_loading_and_provenance(tmp_path, monkeypatch):
    torchvision = pytest.importorskip('torchvision')
    from src.models.resnet_colorizer import ResNet18Colorizer
    encoder = torchvision.models.resnet18(weights=None)
    with torch.no_grad():
        encoder.conv1.weight.fill_(0.123)
    path = tmp_path / 'local-fixture.pth'
    torch.save(encoder.state_dict(), path)
    # Test loading separately from hash verification; no real ImageNet weights here.
    monkeypatch.setattr('src.models.resnet_colorizer.verify_weights',
                        lambda requested: (Path(requested), 'synthetic-fixture-sha'))
    model = ResNet18Colorizer(base_channels=2, pretrained=True, weights_path=path)
    assert torch.equal(model.encoder.conv1.weight, encoder.conv1.weight)
    assert model.encoder_initialization['sha256'] == 'synthetic-fixture-sha'
    assert model.encoder_initialization['kind'] == 'imagenet_resnet18_encoder_only'


def test_neutral_head_starts_at_gray_and_can_learn_nonzero_chroma():
    pytest.importorskip('torchvision')
    from src.models.resnet_colorizer import ResNet18Colorizer
    model = ResNet18Colorizer(base_channels=2, output_init='neutral').train()
    sample = torch.rand(2, 1, 64, 64) * 2 - 1
    prediction = model(sample)
    assert torch.equal(prediction, torch.zeros_like(prediction))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    (prediction - 0.1).abs().mean().backward()
    assert model.final[0].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    optimizer.step()
    with torch.inference_mode():
        assert model(sample).abs().sum() > 0


def test_resnet_onnx_export_roundtrip(tmp_path):
    pytest.importorskip('torchvision')
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from src.models.export_onnx import export
    model = build_generator({'generator_arch': 'resnet18_unet', 'base_channels': 2}).eval()
    checkpoint = tmp_path / 'prototype.pt'
    torch.save({'generator': model.state_dict(), 'base_channels': 2, 'image_size': 64,
                'model': 'unet', 'generator_arch': 'resnet18_unet', 'freeze_encoder': True,
                'pretrained_encoder': False, 'epoch': 0}, checkpoint)
    report = export(checkpoint, tmp_path / 'onnx' / 'colorizer.onnx')
    assert report['generator_arch'] == 'resnet18_unet'
    assert report['max_abs_error'] < 1e-4
    assert len(report['parity_probes']) == 5
