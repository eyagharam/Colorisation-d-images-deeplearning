"""Shared CIELAB pipeline used for ONNX-based backend colorization."""
from __future__ import annotations
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.color import rgb2lab
from src.data.color import normalized_lab_to_rgb


class ONNXColorizer:
    def __init__(self, model_path: str | Path = 'models/export/colorizer.onnx'):
        import onnxruntime as ort
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(self.model_path), providers=['CPUExecutionProvider'])
        metadata = self.model_path.parent / 'metadata.json'
        if not metadata.exists():
            raise FileNotFoundError(f'Missing ONNX metadata: {metadata}')
        self.metadata = json.loads(metadata.read_text(encoding='utf-8'))
        self.size = int(self.metadata['image_size'])
        self.model_version = self.metadata.get('model_version', self.model_path.name)

    def predict_bytes(self, raw: bytes) -> tuple[bytes, float]:
        if not raw:
            raise ValueError('Image file is empty')
        try:
            with Image.open(io.BytesIO(raw)) as source:
                source.verify()
            with Image.open(io.BytesIO(raw)) as source:
                # Converted to grayscale, not RGB color data, for truly B&W inference.
                gray = ImageOps.fit(ImageOps.exif_transpose(source).convert('L'),
                                    (self.size, self.size), method=Image.Resampling.BICUBIC)
                rgb_gray = np.asarray(gray.convert('RGB'), dtype=np.float32) / 255.0
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError('Invalid or unsupported image') from exc
        lab = rgb2lab(rgb_gray)
        l = ((lab[..., 0] / 50.0) - 1.0).astype(np.float32)[None]
        start = time.perf_counter()
        predicted = self.session.run(None, {'L': l[None]})[0][0]
        latency_ms = (time.perf_counter() - start) * 1000
        rgb = normalized_lab_to_rgb(l, predicted)
        from backend.app.monitoring import record_prediction
        record_prediction(latency_ms, float(np.mean((l+1.0)/2.0)),
                          float(np.mean(np.linalg.norm(predicted, axis=0))))
        output = Image.fromarray(np.uint8((np.clip(rgb, 0, 1) * 255).round()), 'RGB')
        buf = io.BytesIO(); output.save(buf, format='PNG')
        return buf.getvalue(), latency_ms
