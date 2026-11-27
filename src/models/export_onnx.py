"""Export a trained generator to ONNX and assert numerical parity."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.models.train import load_generator


def read_validation_report(path: str | Path, checkpoint: str | Path, checksum: str) -> dict:
    """Accept validation evidence for this checkpoint; never substitute test metrics."""
    evidence = json.loads(Path(path).read_text(encoding='utf-8'))
    if Path(evidence.get('checkpoint', '')).resolve() != Path(checkpoint).resolve():
        raise ValueError('Validation report references another checkpoint')
    if evidence.get('split') != 'validation':
        raise ValueError('Expected a validation report, not a test report')
    count = evidence.get('n_images')
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError('Validation report needs a positive n_images')
    metrics = evidence.get('metrics')
    if not isinstance(metrics, dict):
        raise ValueError('Validation report is missing metrics')
    for key in ('psnr', 'ssim', 'delta_e00', 'mae_ab'):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f'Invalid validation metric: {key}')
    if evidence.get('checkpoint_sha256') and evidence['checkpoint_sha256'] != checksum:
        raise ValueError('Validation report checkpoint checksum does not match')
    return evidence


def export(checkpoint='models/checkpoints/pix2pix_best.pt',
           output='models/export/colorizer.onnx', tolerance=0.025,
           validation_report: str | Path | None = None):
    output = Path(output)
    if output.suffix.lower() != '.onnx':
        raise ValueError('Output must have the .onnx extension')
    for target in (output, output.with_name(output.name + '.data'), output.parent / 'metadata.json'):
        if target.exists():
            raise FileExistsError(f'Export already exists: {target}; choose a new directory')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    try:
        import onnxruntime as ort
        import onnx
    except ImportError as exc:
        raise RuntimeError('Install onnx and onnxruntime (requirements-mlops.txt)') from exc
    model, meta = load_generator(checkpoint, 'cpu')
    checksum = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    evidence = (read_validation_report(validation_report, checkpoint, checksum)
                if validation_report else None)
    size = int(meta['image_size'])
    input_tensor = torch.linspace(-1, 1, size * size, dtype=torch.float32).reshape(1, 1, size, size)
    output.parent.mkdir(parents=True, exist_ok=True)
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
    random_input = torch.rand(input_tensor.shape, generator=torch.Generator().manual_seed(42)) * 2 - 1
    parity = {}
    for name, probe in [('ramp', input_tensor), ('zero', torch.zeros_like(input_tensor)),
                        ('dark', -torch.ones_like(input_tensor)),
                        ('bright', torch.ones_like(input_tensor)), ('random', random_input)]:
        with torch.inference_mode():
            expected = model(probe).cpu().numpy()
        actual = sess.run(None, {'L': probe.numpy()})[0]
        if actual.shape != expected.shape:
            raise AssertionError(f'ONNX output shape mismatch for {name}')
        difference = float(np.max(np.abs(expected - actual)))
        if not np.isfinite(difference) or difference > tolerance:
            raise AssertionError(f'ONNX parity failed for {name}: {difference:.6f} > {tolerance}')
        parity[name] = difference
    max_diff = max(parity.values())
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
              'model_name': meta['model'],
              'generator_arch': meta.get('generator_arch', 'unet'),
              'output_init': meta.get('output_init', 'default'),
              'model_version': f"{meta['model']}-coco{size}-epoch{meta.get('epoch', 'unknown')}-{checksum[:8]}",
              'checkpoint_epoch': meta.get('epoch'), 'checkpoint_sha256': checksum,
              'parity_probes': parity,
              'selection_validation': meta.get('validation', {}),
              'validation': evidence['metrics'] if evidence else meta.get('validation', {}),
              'validation_n_images': evidence['n_images'] if evidence else None,
              'validation_scope': 'attached_validation_report' if evidence else 'checkpoint_selection_metrics'}
    if evidence:
        report['validation_report'] = str(validation_report)
        report['validation_report_sha256'] = hashlib.sha256(
            Path(validation_report).read_bytes()).hexdigest()
        report['validation_checkpoint_match'] = (
            'sha256' if evidence.get('checkpoint_sha256') else 'path_only_legacy_report'
        )
    artifacts = [output]
    external = output.with_name(output.name + '.data')
    if external.is_file():
        artifacts.append(external)
    report['artifacts'] = [
        {'name': path.name, 'bytes': path.stat().st_size,
         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in artifacts
    ]
    (output.parent / 'metadata.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='models/checkpoints/pix2pix_best.pt')
    p.add_argument('--output', default='models/export/colorizer.onnx')
    p.add_argument('--validation-report', type=Path,
                   help='Attach validation metrics for this checkpoint to export metadata')
    a=p.parse_args()
    export(a.checkpoint, a.output, validation_report=a.validation_report)


if __name__ == '__main__':
    main()
