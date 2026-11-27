"""Frozen CPU comparison on a reproducible validation sample; no training/downloads."""
import argparse
import csv
import hashlib
import json
import random
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.color import normalized_lab_to_rgb
from src.data.dataset import CocoLabDataset
from src.models.train import load_generator
from src.utils.metrics import image_metrics, mean_metrics


def select_paths(paths, count, seed):
    ordered = sorted(paths, key=lambda path: path.as_posix())
    if len(set(ordered)) != len(ordered):
        raise ValueError('Validation manifest contains duplicate paths')
    if not 1 <= count <= len(ordered):
        raise ValueError('count must be between 1 and the validation size')
    return random.Random(seed).sample(ordered, count)


def color_stats(predicted, reference):
    predicted = predicted * 128.0
    reference = reference * 128.0
    chroma = np.linalg.norm(predicted, axis=0)
    return {'chroma_prediction': float(chroma.mean()),
            'chroma_reference': float(np.linalg.norm(reference, axis=0).mean()),
            'neutral_pixels_percent': float(100 * (chroma < 5).mean()),
            'a_mean': float(predicted[0].mean()), 'b_mean': float(predicted[1].mean())}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def perceptual_distance(scorer, predicted_rgb, reference_rgb):
    def tensor(rgb):
        return torch.from_numpy(np.moveaxis(rgb.copy(), -1, 0))[None] * 2 - 1
    value = float(scorer(tensor(predicted_rgb), tensor(reference_rgb)).item())
    if not np.isfinite(value):
        raise ValueError('Nonfinite LPIPS score')
    return value


def compare(unet_checkpoint, pix2pix_checkpoint, output, *, count=64, gallery_count=24,
            seed=42, manifest='data/processed/manifests/validation.csv', lpips_net=None,
            candidate_checkpoint=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new output directory to preserve existing reviews')
    manifest = Path(manifest)
    if manifest.name != 'validation.csv':
        raise ValueError('This diagnostic is restricted to the validation manifest')
    if not 1 <= gallery_count <= count:
        raise ValueError('gallery_count must be between 1 and count')
    if lpips_net not in (None, 'squeeze'):
        raise ValueError('Use lpips_net=squeeze for this lightweight diagnostic')
    checkpoints = {'unet': Path(unet_checkpoint), 'pix2pix': Path(pix2pix_checkpoint)}
    if candidate_checkpoint is not None:
        checkpoints['candidate'] = Path(candidate_checkpoint)
    models, metadata = {}, {}
    for name, checkpoint in checkpoints.items():
        models[name], metadata[name] = load_generator(checkpoint, 'cpu')
        if name != 'candidate' and metadata[name]['model'] != name:
            raise ValueError('Checkpoint model family does not match its comparison slot')
    size = int(metadata['unet']['image_size'])
    if any(int(meta['image_size']) != size for meta in metadata.values()):
        raise ValueError('Use checkpoints with identical input sizes')
    dataset = CocoLabDataset(manifest, size=size, augment=False)
    dataset.paths = select_paths(dataset.paths, count, seed)
    scorer = None
    if lpips_net:
        cache = Path(torch.hub.get_dir()) / 'checkpoints/squeezenet1_1-b8a52dc0.pth'
        if not cache.is_file():
            raise FileNotFoundError('Prepare LPIPS-SqueezeNet weights explicitly in TORCH_HOME; no implicit download')
        import lpips
        scorer = lpips.LPIPS(net=lpips_net, version='0.1', verbose=False).cpu().eval()
    output.mkdir(parents=True, exist_ok=False)
    selection = output / 'selection.csv'
    with selection.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image_path'])
        writer.writeheader()
        writer.writerows({'image_path': str(path)} for path in dataset.paths)
    rows, pages, page_images = [], [], []

    def save_page():
        page = len(pages) + 1
        columns = len(page_images[0][1])
        fig, axes = plt.subplots(len(page_images), columns,
                                 figsize=(3 * columns, len(page_images) * 3), squeeze=False)
        try:
            for row_index, (path, images) in enumerate(page_images):
                for column, (title, image) in enumerate(images.items()):
                    ax = axes[row_index, column]
                    ax.imshow(image, vmin=0, vmax=1)
                    ax.axis('off')
                    ax.set_title(f'{title}\n{path.name}' if column == 0 else title, fontsize=9)
            fig.tight_layout()
            target = output / f'gallery_{page:02}.png'
            fig.savefig(target, dpi=110)
            pages.append(target.name)
        finally:
            plt.close(fig)
        page_images.clear()

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for index in range(len(dataset)):
                l_tensor, ab_tensor = dataset[index]
                l, reference = l_tensor.numpy(), ab_tensor.numpy()
                predictions = {'gray': np.zeros_like(reference)}
                predictions.update({name: model(l_tensor[None])[0].numpy()
                                    for name, model in models.items()})
                reference_rgb = normalized_lab_to_rgb(l, reference)
                for name, prediction in predictions.items():
                    row = {'image_path': str(dataset.paths[index]), 'model': name,
                           **image_metrics(l, prediction, reference),
                           **color_stats(prediction, reference)}
                    if scorer is not None:
                        row['lpips_squeeze_v0_1'] = perceptual_distance(
                            scorer, normalized_lab_to_rgb(l, prediction), reference_rgb)
                    rows.append(row)
                if index < gallery_count:
                    images = {'Gray': normalized_lab_to_rgb(l, predictions['gray']),
                              'Reference': reference_rgb,
                              'U-Net': normalized_lab_to_rgb(l, predictions['unet']),
                              'Pix2Pix': normalized_lab_to_rgb(l, predictions['pix2pix'])}
                    if 'candidate' in predictions:
                        arch = metadata['candidate'].get('generator_arch', 'unet')
                        images[f'Candidate ({arch})'] = normalized_lab_to_rgb(l, predictions['candidate'])
                    page_images.append((dataset.paths[index], images))
                    if len(page_images) == 4 or index + 1 == gallery_count:
                        save_page()
    finally:
        torch.set_num_threads(threads)
    with (output / 'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in ('gray', *models):
        scores = [{k: value for k, value in row.items() if k not in ('image_path', 'model')}
                  for row in rows if row['model'] == name]
        summary[name] = mean_metrics(scores)
        target = summary[name]['chroma_reference']
        summary[name]['chroma_ratio'] = summary[name]['chroma_prediction'] / target if target > 1e-6 else None
    with (output / 'visual_review.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        columns = ['image_path', 'gallery']
        columns += [f'{name}_plausibility_1_5' for name in models]
        columns += [f'{name}_color_bleeding_0_2' for name in models]
        columns += ['notes']
        writer.writerow(columns)
        for index, path in enumerate(dataset.paths[:gallery_count]):
            writer.writerow([str(path), pages[index // 4]] + [''] * (2 * len(models) + 1))
    result = {'split': 'validation', 'n_images': count, 'gallery_images': gallery_count,
              'seed': seed, 'manifest_sha256': sha256(manifest),
              'selection_sha256': sha256(selection), 'image_size': size, 'device': 'cpu',
              'checkpoints': {name: {'path': str(path), 'sha256': sha256(path),
                                     'epoch': metadata[name]['epoch'],
                                     'model_family': metadata[name]['model'],
                                     'generator_arch': metadata[name].get('generator_arch', 'unet')}
                              for name, path in checkpoints.items()},
              'summary': summary, 'galleries': pages,
              'perceptual': ({'metric': 'LPIPS', 'network': 'squeeze', 'version': '0.1',
                              'packages': {pkg: version(pkg) for pkg in ('lpips', 'torchvision', 'torch')}}
                             if scorer is not None else None),
              'protocol': 'Fixed center crop; true Lab L input; no augmentation or saturation gain.',
              'limitations': 'Exploratory sample, not final test or web full-frame evaluation. '
                             'Raw ab chroma is descriptive, not a quality objective. '
                             'FID not computed; visual review remains unscored. '
                             'LPIPS is optional; different LPIPS backbones are not interchangeable.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unet', default='models/checkpoints/unet_coco128_full_best.pt')
    parser.add_argument('--pix2pix', default='models/checkpoints/pix2pix_coco128_full_best.pt')
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--gallery-count', type=int, default=24)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--candidate', help='Additional checkpoint compared with both existing baselines')
    parser.add_argument('--manifest', default='data/processed/manifests/validation.csv')
    parser.add_argument('--lpips-net', choices=['squeeze'],
                        help='Opt in to LPIPS-SqueezeNet; downloads backbone weights on first use')
    args = parser.parse_args()
    compare(args.unet, args.pix2pix, args.output, count=args.count,
            gallery_count=args.gallery_count, seed=args.seed, lpips_net=args.lpips_net,
            candidate_checkpoint=args.candidate, manifest=args.manifest)


if __name__ == '__main__':
    main()
