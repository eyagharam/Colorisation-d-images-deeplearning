"""Real ONNX photo previews; no training, saturation gain or quality score without a reference."""
import argparse
import gc
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

def preview(images, output):
    from backend.app.inference import ONNXColorizer
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a fresh photo-preview directory')
    images = [Path(p) for p in images]
    if any(not p.is_file() for p in images):
        raise FileNotFoundError('A requested input photograph is missing')
    output.mkdir(parents=True)
    os.environ['MONITOR_LOG'] = str(output / 'preview_events.jsonl')
    rows = []
    for name, path in [('unet_original', 'models/export/unet_coco128_epoch7/colorizer.onnx'),
                       ('resnet18_full', 'models/export/unet_resnet18_coco128_epoch4/colorizer.onnx'),
                       ('latent_experimental', 'models/export/latent_resnet18_pilot/colorizer.onnx')]:
        model = ONNXColorizer(path)
        for source in images:
            raw = source.read_bytes()
            variants = [None] if not model.latent_dim else [0.0, 0.5, 1.0]
            for alpha in variants:
                z = None
                if alpha is not None:
                    a = np.random.default_rng(17).standard_normal((1, model.latent_dim))
                    b = np.random.default_rng(42).standard_normal((1, model.latent_dim))
                    z = ((1 - alpha) * a + alpha * b).astype(np.float32)
                png, latency = model.predict_bytes(raw, z=z)
                suffix = '' if alpha is None else f'_alpha{alpha:.1f}'
                target = output / f'{source.stem}_{name}{suffix}.png'
                target.write_bytes(png)
                with Image.open(io.BytesIO(png)) as result:
                    size = list(result.size)
                rows.append({'input': str(source), 'input_sha256': hashlib.sha256(raw).hexdigest(),
                             'output': str(target), 'model_version': model.model_version,
                             'alpha': alpha, 'size': size, 'onnx_latency_ms': latency})
        del model
        gc.collect()
    (output / 'manifest.json').write_text(json.dumps({'previews': rows,
        'protocol': 'Original luminance, original dimensions, true ONNX outputs, no saturation gain.',
        'limitations': 'No color reference: no PSNR, LPIPS, or historic-color accuracy claims.'}, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.chdir(root)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', nargs='+', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    preview(a.images, a.output)
