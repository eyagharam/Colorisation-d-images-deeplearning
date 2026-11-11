"""Export a trained generator to ONNX and assert numerical parity."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.models.train import load_generator


def export(checkpoint='models/checkpoints/pix2pix_best.pt',
           output='models/export/colorizer.onnx', tolerance=0.025):
    try:
        import onnxruntime as ort
        import onnx
    except ImportError as exc:
        raise RuntimeError('Install onnx and onnxruntime (requirements-mlops.txt)') from exc
    model, meta = load_generator(checkpoint, 'cpu')
    size = int(meta['image_size'])
    input_tensor = torch.linspace(-1, 1, size * size, dtype=torch.float32).reshape(1, 1, size, size)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    # Modern exporter first; documented legacy fallback for unsupported setups.
    try:
        torch.onnx.export(model, (input_tensor,), str(output), input_names=['L'],
                          output_names=['ab'], opset_version=18, dynamo=True)
        exporter = 'dynamo=True'
    except Exception as modern_error:
        print(f'Modern exporter unavailable ({type(modern_error).__name__}); trying legacy exporter')
        torch.onnx.export(model, (input_tensor,), str(output), input_names=['L'],
                          output_names=['ab'], opset_version=18, dynamo=False)
        exporter = 'legacy fallback'
    onnx.checker.check_model(onnx.load(str(output)))
    sess = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    with torch.inference_mode():
        expected = model(input_tensor).cpu().numpy()
    actual = sess.run(None, {'L': input_tensor.numpy()})[0]
    max_diff = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(max_diff) or max_diff > tolerance:
        raise AssertionError(f'ONNX parity failed: {max_diff:.6f} > {tolerance}')
    samples = []
    for _ in range(3):
        sess.run(None, {'L': input_tensor.numpy()})
    for _ in range(12):
        start = time.perf_counter()
        sess.run(None, {'L': input_tensor.numpy()})
        samples.append((time.perf_counter() - start) * 1000)
    report = {'checkpoint': str(checkpoint), 'onnx': str(output), 'image_size': size,
              'max_abs_error': max_diff, 'tolerance': tolerance, 'exporter': exporter,
              'cpu_latency_p50_ms': statistics.median(samples),
              'cpu_latency_p95_ms': float(np.quantile(samples, 0.95)),
              'model_name': meta['model'], 'validation': meta.get('validation', {})}
    (output.parent / 'metadata.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='models/checkpoints/pix2pix_best.pt')
    p.add_argument('--output', default='models/export/colorizer.onnx')
    a=p.parse_args()
    export(a.checkpoint, a.output)


if __name__ == '__main__':
    main()
