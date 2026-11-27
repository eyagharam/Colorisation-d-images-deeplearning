"""CPU FID on a fixed internal-validation sample, with resumable feature caches.

No implicit weights download, no test split, no image or checkpoint modification.
Features are torch-fidelity Inception-v3 pool3 (2048); FID is finite-sample biased.
"""
import argparse
import csv
import gc
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from src.data.color import normalized_lab_to_rgb
from src.data.dataset import CocoLabDataset
from src.models.compare_quality import select_paths, sha256
from src.models.train import load_generator


def frechet_distance(real, fake):
    if real.ndim != 2 or real.shape != fake.shape or len(real) < 2:
        raise ValueError('Use matching feature arrays with at least two samples')
    if not np.isfinite(real).all() or not np.isfinite(fake).all():
        raise ValueError('Nonfinite Inception features')
    real, fake = real.astype(np.float64), fake.astype(np.float64)
    mu_r, mu_f = real.mean(0), fake.mean(0)
    cov_r, cov_f = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
    # Symmetric PSD formulation avoids complex square roots of cov_r @ cov_f.
    eigenvalues, vectors = linalg.eigh(cov_r)
    root_r = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    middle = root_r @ cov_f @ root_r
    trace_root = np.sqrt(np.maximum(linalg.eigvalsh((middle + middle.T) / 2), 0)).sum()
    value = np.square(mu_r - mu_f).sum() + np.trace(cov_r) + np.trace(cov_f) - 2 * trace_root
    return float(max(value, 0))


def inception_score(probabilities, splits=10):
    values = np.asarray(probabilities, dtype=np.float64)
    if (values.ndim != 2 or not 1 <= splits <= len(values) or not np.isfinite(values).all()
            or (values < 0).any() or not np.allclose(values.sum(1), 1, atol=1e-5)):
        raise ValueError('Expected normalized classifier probabilities and valid split count')
    scores = []
    for chunk in np.array_split(values, splits):
        log_ratio = np.log(np.maximum(chunk, 1e-12)) - np.log(np.maximum(chunk.mean(0), 1e-12))
        scores.append(float(np.exp((chunk * log_ratio).sum(1).mean())))
    return {'mean': float(np.mean(scores)), 'std': float(np.std(scores)), 'splits': splits}


def compare_fid(checkpoints, output, weights, *, count=2048, seed=42,
                manifest='data/processed/manifests/validation.csv'):
    if count < 2048:
        raise ValueError('Use at least 2048 images; prefer 5000+ for final reporting')
    weights, output = Path(weights), Path(output)
    if not weights.is_file():
        raise FileNotFoundError('Prepare official torch-fidelity Inception weights explicitly')
    if sha256(weights) != '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2':
        raise ValueError('Official torch-fidelity Inception weights SHA256 mismatch')
    manifest = Path(manifest)
    if manifest.name != 'validation.csv':
        raise ValueError('FID diagnostic requires a validation manifest')
    metadata = {}
    for name, checkpoint in checkpoints.items():
        model, meta = load_generator(checkpoint, 'cpu')
        metadata[name] = {'checkpoint': str(checkpoint), 'sha256': sha256(checkpoint),
                          'epoch': meta['epoch'], 'image_size': meta['image_size']}
        del model
    sizes = {m['image_size'] for m in metadata.values()}
    if len(sizes) != 1:
        raise ValueError('FID comparison requires identical input preprocessing sizes')
    size = sizes.pop()
    dataset = CocoLabDataset(manifest, size=size, augment=False)
    dataset.paths = select_paths(dataset.paths, count, seed)
    identity = {'manifest_sha256': sha256(manifest), 'weights_sha256': sha256(weights),
                'seed': seed, 'count': count, 'models': metadata,
                'features': ['2048', 'logits_unbiased'],
                'packages': {k: version(k) for k in ('torch', 'torchvision', 'torch-fidelity')},
                'paths': [str(p) for p in dataset.paths]}
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / 'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise ValueError('Existing FID cache belongs to a different experiment')
    else:
        identity_path.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    if (output / 'summary.json').exists():
        raise FileExistsError('FID report exists; preserve it and choose a new directory')
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    torch.set_num_threads(1)
    extractor = FeatureExtractorInceptionV3('inception-v3-compat', ['2048', 'logits_unbiased'],
                                           feature_extractor_weights_path=str(weights)).eval()
    started = time.perf_counter()
    for name in ('reference', *checkpoints):
        complete = output / f'{name}.npy'
        probabilities_path = output / f'{name}.probabilities.npy'
        if complete.exists() and probabilities_path.exists():
            values = np.load(complete, mmap_mode='r')
            if values.shape != (count, 2048) or not np.isfinite(values).all():
                raise ValueError('Invalid cached FID features')
            continue
        model = load_generator(checkpoints[name], 'cpu')[0] if name != 'reference' else None
        values = np.empty((count, 2048), dtype=np.float32)
        probabilities = np.empty((count, 1008), dtype=np.float32)
        with torch.inference_mode():
            for index in range(count):
                lightness, target = dataset[index]
                chroma = model(lightness[None])[0] if model is not None else target
                rgb = normalized_lab_to_rgb(lightness.numpy(), chroma.numpy())
                image = torch.from_numpy(np.moveaxis((rgb * 255).round().astype('uint8'), -1, 0).copy())[None]
                features, logits = extractor(image)
                values[index] = features.numpy()[0]
                probabilities[index] = logits.softmax(1).numpy()[0]
                if (index + 1) % 128 == 0:
                    print(f'{name}: {index + 1}/{count}', flush=True)
        np.save(complete, values)
        np.save(probabilities_path, probabilities)
        del model, values, probabilities
    del extractor
    gc.collect()
    reference = np.load(output / 'reference.npy')
    scores = {name: frechet_distance(reference, np.load(output / f'{name}.npy'))
              for name in checkpoints}
    inception_scores = {name: inception_score(np.load(output / f'{name}.probabilities.npy'))
                        for name in ('reference', *checkpoints)}
    result = {'split': 'validation', 'n_images': count, 'seed': seed, 'image_size': size,
              'fid': scores, 'inception_score': inception_scores, 'checkpoints': metadata, 'weights_sha256': identity['weights_sha256'],
              'manifest_sha256': identity['manifest_sha256'], 'elapsed_seconds': time.perf_counter() - started,
              'feature': 'torch-fidelity inception-v3-compat pool3 2048',
              'packages': {k: version(k) for k in ('torch', 'torchvision', 'torch-fidelity', 'scipy')},
              'limitations': 'Internal validation only. Small-sample biased FID; identical samples/preprocessing. '
                              'Not comparable to published FID using different resolutions or datasets. '
                              'IS uses 1008-class torch-fidelity logits; not a measure of conditional color accuracy.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    with (output / 'selection.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['image_path'])
        writer.writerows([str(p)] for p in dataset.paths)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--count', type=int, default=2048)
    p.add_argument('--candidate', required=True)
    p.add_argument('--manifest', default='data/processed/manifests/validation.csv')
    a = p.parse_args()
    compare_fid({'unet': 'models/checkpoints/unet_coco128_full_best.pt',
                 'pix2pix': 'models/checkpoints/pix2pix_coco128_full_best.pt',
                 'candidate': a.candidate}, a.output, a.weights, count=a.count, manifest=a.manifest)


if __name__ == '__main__':
    main()
