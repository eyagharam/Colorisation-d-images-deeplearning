"""Geometry and luminance invariants independent of a downloaded ONNX model."""
import io

import numpy as np
import pytest
from PIL import Image, ImageOps
from skimage.color import rgb2lab

from backend.app.inference import ONNXColorizer


class NeutralSession:
    def run(self, outputs, inputs):
        self.input = inputs['L'].copy()
        return [np.zeros((1, 2, 64, 64), dtype=np.float32)]


@pytest.fixture
def colorizer(tmp_path, monkeypatch):
    monkeypatch.setenv('MONITOR_LOG', str(tmp_path / 'events.jsonl'))
    monkeypatch.setenv('REFERENCE_STATS_PATH', str(tmp_path / 'absent.json'))
    model = ONNXColorizer.__new__(ONNXColorizer)
    model.size = 64
    model.session = NeutralSession()
    return model


@pytest.mark.parametrize('size', [(321, 181), (181, 321), (129, 129), (1, 43)])
def test_preserves_all_pixels_with_neutral_chroma(colorizer, size):
    width, height = size
    # Fine luminance detail would disappear if output RGB were simply upsampled.
    pixels = ((np.indices((height, width)).sum(axis=0) % 2) * 180 + 30).astype('uint8')
    image = io.BytesIO()
    Image.fromarray(pixels).save(image, format='PNG')
    png, latency = colorizer.predict_bytes(image.getvalue())
    with Image.open(io.BytesIO(png)) as output:
        assert output.size == size
        assert output.mode == 'RGB'
        error = np.abs(np.asarray(output).astype(float) - pixels[..., None])
        assert error.max() <= 1
    assert colorizer.session.input.shape == (1, 1, 64, 64)
    assert latency >= 0


def test_model_sees_edges_and_does_not_use_source_chroma(colorizer):
    pixels = np.full((80, 240, 3), (160, 90, 50), dtype='uint8')
    pixels[:, :35] = 0
    pixels[:, -35:] = 255
    source = Image.fromarray(pixels)
    raw = io.BytesIO()
    source.save(raw, format='PNG')
    colorizer.predict_bytes(raw.getvalue())
    received = colorizer.session.input[0, 0]
    assert received[:, 0].mean() < -0.95
    assert received[:, -1].mean() > 0.95
    gray = source.convert('L').resize((64, 64), Image.Resampling.BICUBIC)
    rgb = np.asarray(gray.convert('RGB'), dtype=np.float32) / 255.0
    expected = rgb2lab(rgb)[..., 0] / 50.0 - 1.0
    np.testing.assert_allclose(received, expected, atol=1e-6)


def test_camera_orientation_applied_before_reconstruction(colorizer):
    image = Image.fromarray(np.tile(np.arange(120, dtype='uint8'), (60, 1)))
    exif = image.getexif()
    exif[274] = 6
    raw = io.BytesIO()
    image.save(raw, format='JPEG', exif=exif)
    with Image.open(io.BytesIO(raw.getvalue())) as source:
        expected = np.asarray(ImageOps.exif_transpose(source).convert('L'))
    png, _ = colorizer.predict_bytes(raw.getvalue())
    with Image.open(io.BytesIO(png)) as output:
        assert output.size == (60, 120)
        np.testing.assert_allclose(np.asarray(output)[..., 0], expected, atol=1)


def test_chroma_resized_as_float_and_luminance_retained(colorizer):
    class ColorSession:
        def run(self, outputs, inputs):
            ab = np.zeros((1, 2, 64, 64), dtype=np.float32)
            ab[:, 0] = np.linspace(-0.08, 0.08, 64)[None, :]
            return [ab]

    colorizer.session = ColorSession()
    raw = io.BytesIO()
    Image.new('L', (240, 90), 128).save(raw, format='PNG')
    png, _ = colorizer.predict_bytes(raw.getvalue())
    with Image.open(io.BytesIO(png)) as output:
        lab = rgb2lab(np.asarray(output, dtype=np.float32) / 255.0)
    assert lab[:, 0, 1].mean() < -8
    assert lab[:, -1, 1].mean() > 8
    reference_l = rgb2lab(np.full((1, 1, 3), 128 / 255.0))[0, 0, 0]
    np.testing.assert_allclose(lab[..., 0], reference_l, atol=0.3)


@pytest.mark.parametrize('raw', [b'', b'not an image'])
def test_invalid_image_is_rejected(colorizer, raw):
    with pytest.raises(ValueError):
        colorizer.predict_bytes(raw)


def test_pixel_limit_checked_before_inference(colorizer, monkeypatch):
    monkeypatch.setattr('backend.app.inference.MAX_DECODED_PIXELS', 10)
    raw = io.BytesIO()
    Image.new('L', (4, 4)).save(raw, format='PNG')
    with pytest.raises(ValueError, match='million pixels'):
        colorizer.predict_bytes(raw.getvalue())
    assert not hasattr(colorizer.session, 'input')
