"""Evaluate a frozen generator on an untuned split; optional perceptual metrics.

Official COCO val2017 is reserved for FINAL evaluation. Do not run --split test
while still selecting hyperparameters.
"""
from __future__ import annotations

import argparse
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
             output: str | Path | None = None) -> dict:
    if split not in ('validation', 'test'):
        raise ValueError('split must be validation or test')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, meta = load_generator(checkpoint, device)
    dataset = CocoLabDataset(f'data/processed/manifests/{split}.csv',
                             size=meta['image_size'], augment=False, limit=limit)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    lpips_model = None; fid_model = None
    if compute_lpips:
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError('Install requirements-metrics.txt for LPIPS') from exc
        lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
    if compute_fid:
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
        except ImportError as exc:
            raise RuntimeError('Install requirements-metrics.txt for FID') from exc
        if len(dataset) < 2048:
            raise ValueError('Use >=2048 real and generated images for a more meaningful FID estimate')
        fid_model = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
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
    result = {'checkpoint': str(checkpoint), 'split': split, 'n_images': len(dataset),
              'metrics': metrics, 'notes': 'CIELAB-based evaluation, same fixed geometric preprocessing'}
    output = Path(output or f'reports/metrics/{Path(checkpoint).stem}_{split}.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    if first:
        save_examples(*first, Path('reports/figures') / f'{Path(checkpoint).stem}_{split}.png')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--limit', type=int)
    p.add_argument('--lpips', action='store_true')
    p.add_argument('--fid', action='store_true')
    p.add_argument('--output')
    a = p.parse_args()
    evaluate(a.checkpoint, split=a.split, limit=a.limit,
             compute_lpips=a.lpips, compute_fid=a.fid, output=a.output)


if __name__ == '__main__':
    main()
