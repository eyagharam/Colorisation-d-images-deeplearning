"""Measure real ONNX service inference and process RSS; no synthetic speed claim."""
import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import psutil

from backend.app.inference import ONNXColorizer


def benchmark(model_path, output, repeats=20):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Benchmark report exists')
    os.environ['MONITOR_LOG'] = str(output.with_suffix('.events.jsonl'))
    process = psutil.Process()
    before = process.memory_info().rss
    colorizer = ONNXColorizer(model_path)
    raw = io.BytesIO()
    # Fixed procedural luminance input; no dataset or private photograph is copied.
    ramp = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    Image.fromarray(ramp).save(raw, format='PNG')
    raw = raw.getvalue()
    colorizer.predict_bytes(raw)
    onnx, total, peak = [], [], process.memory_info().rss
    for _ in range(repeats):
        started = time.perf_counter()
        png, latency = colorizer.predict_bytes(raw)
        total.append((time.perf_counter() - started) * 1000)
        onnx.append(latency)
        peak = max(peak, process.memory_info().rss)
        with Image.open(io.BytesIO(png)) as image:
            assert image.size == (640, 480)
    def stats(values):
        return {name: float(np.percentile(values, q)) for name, q in [('p50_ms', 50), ('p95_ms', 95)]}
    with Path(model_path).open('rb') as stream:
        model_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'model_path': str(model_path), 'model_sha256': model_sha, 'device': 'cpu',
              'input_size': [640, 480], 'model_input_size': colorizer.size, 'warmups': 1,
              'repeats': repeats, 'onnx_only': stats(onnx), 'decode_to_png': stats(total),
              'process_rss_before_load_mb': before / 2**20, 'observed_process_rss_peak_mb': peak / 2**20,
              'limitations': 'Process RSS, includes Python and imports; observed between calls, not allocator maximum. '
                              'No HTTP/network/browser latency. Procedural image, concurrent training may affect timing.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--repeats', type=int, default=20)
    a = p.parse_args()
    if a.repeats < 2:
        p.error('Use at least two repetitions')
    benchmark(a.model, a.output, a.repeats)


if __name__ == '__main__':
    main()
