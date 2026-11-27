"""Shared CIELAB pipeline used for ONNX-based backend colorization."""
from __future__ import annotations
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.color import rgb2lab
from src.data.color import normalized_lab_to_rgb


# Bound decoded arrays separately from the compressed upload size.
MAX_DECODED_PIXELS = 8_000_000


def _normalized_lightness(gray: Image.Image) -> np.ndarray:
    """Exact grayscale sRGB -> normalized Lab L, without a full-resolution RGB copy."""
    ramp = np.arange(256, dtype=np.float32) / 255.0
    rgb = np.repeat(ramp[:, None, None], 3, axis=2)
    lookup = (rgb2lab(rgb)[:, 0, 0] / 50.0 - 1.0).astype(np.float32)
    return lookup[np.asarray(gray)][None]


class ONNXColorizer:
    def __init__(self, model_path: str | Path = 'models/export/colorizer.onnx'):
        import onnxruntime as ort
        self.model_path = Path(model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(os.getenv('ONNX_NUM_THREADS', '1')))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                           providers=['CPUExecutionProvider'])
        metadata = self.model_path.parent / 'metadata.json'
        if not metadata.exists():
            raise FileNotFoundError(f'Missing ONNX metadata: {metadata}')
        self.metadata = json.loads(metadata.read_text(encoding='utf-8'))
        self.size = int(self.metadata['image_size'])
        self.model_version = self.metadata.get('model_version', self.model_path.name)
        names = {item.name for item in self.session.get_inputs()}
        self.latent_dim = int(self.metadata.get('latent_dim', 0))
        if ('z' in names) != (self.latent_dim > 0):
            raise ValueError('Latent metadata differs from ONNX input contract')

    def predict_bytes(self, raw: bytes, *, z=None) -> tuple[bytes, float]:
        if not raw:
            raise ValueError('Image file is empty')
        try:
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > MAX_DECODED_PIXELS:
                    raise ValueError('Image exceeds 8 million pixels; resize before uploading')
                source.verify()
            with Image.open(io.BytesIO(raw)) as source:
                # Preserve every pixel after applying the camera orientation.
                gray = ImageOps.exif_transpose(source).convert('L')
        except ValueError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError('Invalid or unsupported image') from exc
        # Only the model input is square. Unlike ImageOps.fit, resize discards no borders.
        small_gray = gray.resize((self.size, self.size), Image.Resampling.BICUBIC)
        l = _normalized_lightness(small_gray)
        start = time.perf_counter()
        inputs = {'L': l[None]}
        dim = getattr(self, 'latent_dim', 0)
        if dim:
            z = np.zeros((1, dim), dtype=np.float32) if z is None else np.asarray(z, dtype=np.float32)
            if z.shape != (1, dim) or not np.isfinite(z).all():
                raise ValueError('Invalid latent vector')
            inputs['z'] = z
        elif z is not None:
            raise ValueError('This model has no learned latent input')
        predicted = self.session.run(None, inputs)[0][0]
        latency_ms = (time.perf_counter() - start) * 1000
        # Interpolate chroma as float planes, retaining the original high-resolution L.
        ab = np.stack([
            np.asarray(Image.fromarray(channel).resize(gray.size, Image.Resampling.BILINEAR))
            for channel in predicted
        ])
        original_l = _normalized_lightness(gray)
        # Bound temporary Lab/RGB conversion buffers on memory-constrained machines.
        pixels = np.empty((gray.height, gray.width, 3), dtype=np.uint8)
        for top in range(0, gray.height, 256):
            rows = slice(top, top + 256)
            rgb = normalized_lab_to_rgb(original_l[:, rows], ab[:, rows])
            pixels[rows] = np.uint8((rgb * 255).round())
        from backend.app.monitoring import record_prediction
        record_prediction(latency_ms, float((np.mean(original_l)+1.0)/2.0),
                          float(np.mean(np.linalg.norm(predicted, axis=0))))
        output = Image.fromarray(pixels)
        buf = io.BytesIO(); output.save(buf, format='PNG')
        return buf.getvalue(), latency_ms
