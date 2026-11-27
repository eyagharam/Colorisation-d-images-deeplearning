"""Evaluate a frozen generator on an untuned split; optional perceptual metrics.

Official COCO val2017 is reserved for FINAL evaluation. Do not run --split test
while still selecting hyperparameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.dataset import CocoLabDataset
from src.data.color import normalized_lab_to_rgb
from src.models.train import load_generator
from src.utils.metrics import image_metrics, mean_metrics
from src.utils.visualization import save_examples


def _as_rgb(l, ab):
    return normalized_lab_to_rgb(l, ab)


def evaluate(checkpoint: str | Path, *, split: str = 'validation', limit: int | None = None,
             compute_lpips: bool = False, compute_fid: bool = False,
             output: str | Path | None = None, lpips_net: str = 'squeeze',
             fid_weights: str | Path | None = None, save_figure: bool = True,
             manifest: str | Path | None = None) -> dict:
    if split not in ('validation', 'test'):
        raise ValueError('split must be validation or test')
    manifest = Path(manifest or f'data/processed/manifests/{split}.csv')
    if manifest.name != f'{split}.csv':
        raise ValueError('Explicit manifest basename must match the evaluation split')
    output = Path(output or f'reports/metrics/{Path(checkpoint).stem}_{split}.json')
    figure = Path('reports/figures') / f'{Path(checkpoint).stem}_{split}.png'
    if output.exists() or (save_figure and figure.exists()):
        raise FileExistsError('Evaluation outputs exist; preserve them or choose fresh output/--no-figure')
    torch.set_num_threads(1)
    device = torch.device('cpu')
    model, meta = load_generator(checkpoint, device)
    dataset = CocoLabDataset(manifest,
                             size=meta['image_size'], augment=False, limit=limit)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    lpips_model = None; fid_model = None
    if compute_lpips:
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError('Install requirements-metrics.txt for LPIPS') from exc
        if lpips_net not in ('squeeze', 'alex'):
            raise ValueError('Unsupported LPIPS backbone')
        filename = 'squeezenet1_1-b8a52dc0.pth' if lpips_net == 'squeeze' else 'alexnet-owt-7be5be79.pth'
        if not (Path(torch.hub.get_dir()) / 'checkpoints' / filename).is_file():
            raise FileNotFoundError('Prepare LPIPS backbone explicitly in TORCH_HOME; no implicit download')
        lpips_model = lpips.LPIPS(net=lpips_net, verbose=False).to(device).eval()
    if compute_fid:
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
        except ImportError as exc:
            raise RuntimeError('Install requirements-metrics.txt for FID') from exc
        if len(dataset) < 2048:
            raise ValueError('Use >=2048 real and generated images for a more meaningful FID estimate')
        if fid_weights is None or not Path(fid_weights).is_file():
            raise FileNotFoundError('Pass --fid-weights pointing to the prepared local Inception weights')
        if hashlib.sha256(Path(fid_weights).read_bytes()).hexdigest() != '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2':
            raise ValueError('Official Inception weights checksum mismatch')
        fid_model = FrechetInceptionDistance(feature=2048, normalize=False,
                  feature_extractor_weights_path=str(fid_weights)).to(device)
    rows = []; lpips_vals = []; first = None
    with torch.inference_mode():
        for l, ab in tqdm(loader, desc=f'Evaluate {meta["model"]}/{split}', leave=False):
            l, ab = l.to(device), ab.to(device)
            pred = model(l)
            if first is None:
                first = (l.cpu(), ab.cpu(), pred.cpu())
            for j in range(len(l)):
                src_l = l[j].cpu().numpy()
                true_ab = ab[j].cpu().numpy()
                pred_ab = pred[j].cpu().numpy()
                rows.append(image_metrics(src_l, pred_ab, true_ab))
                if lpips_model or fid_model:
                    ref_rgb = _as_rgb(src_l, true_ab)
                    out_rgb = _as_rgb(src_l, pred_ab)
                    if lpips_model:
                        def tensor(rgb):
                            return torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).to(device).float() * 2 - 1
                        score = lpips_model(tensor(ref_rgb), tensor(out_rgb))
                        lpips_vals.append(float(score.item()))
                    if fid_model:
                        def fid_tensor(rgb):
                            return torch.from_numpy((np.clip(rgb, 0, 1) * 255).round().astype('uint8')).permute(2, 0, 1).unsqueeze(0).to(device)
                        fid_model.update(fid_tensor(ref_rgb), real=True)
                        fid_model.update(fid_tensor(out_rgb), real=False)
    metrics = mean_metrics(rows)
    if lpips_model:
        metrics['lpips'] = float(np.mean(lpips_vals))
    if fid_model:
        metrics['fid'] = float(fid_model.compute().item())
    with Path(checkpoint).open('rb') as stream:
        checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_sha,
              'manifest_sha256': hashlib.sha256(dataset.manifest.read_bytes()).hexdigest(),
              'manifest': str(manifest),
              'split': split, 'n_images': len(dataset), 'image_size': meta['image_size'],
              'device': str(device), 'lpips_backbone': lpips_net if compute_lpips else None,
              'fid_feature': 'torch-fidelity pool3 2048' if compute_fid else None,
              'metrics': metrics, 'notes': 'CIELAB-based evaluation, same fixed geometric preprocessing'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    if first and save_figure:
        save_examples(*first, figure)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--limit', type=int)
    p.add_argument('--lpips', action='store_true')
    p.add_argument('--fid', action='store_true')
    p.add_argument('--lpips-net', choices=['squeeze', 'alex'], default='squeeze')
    p.add_argument('--fid-weights')
    p.add_argument('--no-figure', action='store_true')
    p.add_argument('--output')
    p.add_argument('--manifest', help='Explicit reviewed manifest; basename must match --split')
    a = p.parse_args()
    evaluate(a.checkpoint, split=a.split, limit=a.limit,
             compute_lpips=a.lpips, compute_fid=a.fid, output=a.output,
             lpips_net=a.lpips_net, fid_weights=a.fid_weights, save_figure=not a.no_figure,
             manifest=a.manifest)


if __name__ == '__main__':
    main()
