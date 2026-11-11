"""Train independent U-Net baseline or conditional Pix2Pix with MLflow.

Run from project root: python -m src.models.train --config configs/unet.yaml
By default uses real COCO, full train and a validation subset for each epoch.
Use notebook smoke-mode overrides before launching expensive full training.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.dataset import CocoLabDataset
from src.models.architecture import PatchDiscriminator, UNetGenerator
from src.models.losses import discriminator_objective, generator_objective
from src.utils.metrics import image_metrics, mean_metrics
from src.utils.visualization import save_examples


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if config['model'] not in {'unet', 'pix2pix'}:
        raise ValueError('model must be unet or pix2pix')
    return config


def load_generator(checkpoint: str | Path, device: str | torch.device = 'cpu'):
    """Load only locally-produced trusted state dictionaries (never untrusted files)."""
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = UNetGenerator(int(ckpt['base_channels']))
    model.load_state_dict(ckpt['generator'])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def validation_epoch(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    rows = []
    first = None
    for l, ab in loader:
        l, ab = l.to(device), ab.to(device)
        pred = model(l)
        if first is None:
            first = (l.detach().cpu(), ab.detach().cpu(), pred.detach().cpu())
        for i in range(len(l)):
            rows.append(image_metrics(l[i].cpu().numpy(), pred[i].cpu().numpy(),
                                      ab[i].cpu().numpy()))
    return mean_metrics(rows), first


def train(config_path: str | Path, *, train_limit: int | None = None,
          validation_limit: int | None = None, epochs: int | None = None,
          image_size: int | None = None, batch_size: int | None = None,
          base_channels: int | None = None, smoke: bool = False) -> dict:
    """Execute training and return best checkpoint and last validation metrics.

    In smoke mode, checkpoint paths are isolated so they cannot overwrite a full run.
    """
    import mlflow

    cfg = load_yaml(config_path)
    if train_limit is not None:
        cfg['max_train_samples'] = int(train_limit)
    if validation_limit is not None:
        cfg['max_validation_samples'] = int(validation_limit)
    if epochs is not None:
        cfg['epochs'] = int(epochs)
    if image_size is not None:
        cfg['image_size'] = int(image_size)
    if batch_size is not None:
        cfg['batch_size'] = int(batch_size)
    if base_channels is not None:
        cfg['base_channels'] = int(base_channels)
    if smoke:
        cfg['checkpoint'] = str(Path('models/checkpoints') / f"{Path(cfg['checkpoint']).stem}_smoke.pt")
        cfg['report'] = str(Path('reports/metrics') / f"{Path(cfg['report']).stem}_smoke.json")
        cfg['experiment'] = cfg['experiment'] + '_smoke'
    if cfg['epochs'] < 1:
        raise ValueError('epochs must be >=1')
    set_seed(int(cfg['seed']))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training = CocoLabDataset('data/processed/manifests/train.csv',
                              size=int(cfg['image_size']), augment=True,
                              limit=cfg.get('max_train_samples'))
    validation = CocoLabDataset('data/processed/manifests/validation.csv',
                                size=int(cfg['image_size']), augment=False,
                                limit=cfg.get('max_validation_samples'))
    kwargs = dict(num_workers=int(cfg['num_workers']), pin_memory=(device.type == 'cuda'))
    train_loader = DataLoader(training, batch_size=int(cfg['batch_size']),
                              shuffle=True, **kwargs)
    val_loader = DataLoader(validation, batch_size=int(cfg['batch_size']),
                            shuffle=False, **kwargs)
    generator = UNetGenerator(int(cfg['base_channels'])).to(device)
    pix2pix = cfg['model'] == 'pix2pix'
    discriminator = (PatchDiscriminator(int(cfg['base_channels']),
                      spectral=bool(cfg.get('spectral_norm', False))).to(device)
                      if pix2pix else None)
    gen_optimizer = torch.optim.Adam(generator.parameters(), lr=float(cfg['learning_rate']), betas=(0.5, 0.999))
    disc_optimizer = (torch.optim.Adam(discriminator.parameters(), lr=float(cfg['learning_rate']),
                   betas=(0.5, 0.999)) if pix2pix else None)
    checkpoint = Path(cfg['checkpoint']); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(cfg['report']); report_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg.get('mlflow_uri', 'sqlite:///mlflow.db'))
    mlflow.set_experiment(cfg['experiment'])
    best_value, stale, best_metrics, best_epoch = float('inf'), 0, None, 0
    summary = {}
    with mlflow.start_run(run_name=f"{cfg['model']}-{'smoke' if smoke else 'training'}") as active_run:
        mlflow.log_params({k: v for k, v in cfg.items() if v is not None and isinstance(v, (str, bool, int, float))})
        mlflow.set_tags({'data': 'COCO2017', 'colorspace': 'CIELAB', 'mode': 'smoke' if smoke else 'full',
                         'model_family': cfg['model']})
        for epoch in range(1, cfg['epochs'] + 1):
            generator.train()
            if discriminator is not None:
                discriminator.train()
            train_loss = 0.0; disc_loss = 0.0; n_batches = 0
            for l, ab in tqdm(train_loader, desc=f"{cfg['model']} epoch {epoch}/{cfg['epochs']}", leave=False):
                l, ab = l.to(device), ab.to(device)
                pred = generator(l)
                if discriminator is None:
                    loss_g = nn.functional.l1_loss(pred, ab)
                    gen_optimizer.zero_grad(set_to_none=True)
                    loss_g.backward()
                    gen_optimizer.step()
                else:
                    # Discriminator update uses detached fake image.
                    disc_optimizer.zero_grad(set_to_none=True)
                    logits_real = discriminator(l, ab)
                    logits_fake = discriminator(l, pred.detach())
                    loss_d = discriminator_objective(logits_real, logits_fake)
                    loss_d.backward()
                    disc_optimizer.step()
                    # Freeze D parameters during generator update; retain gradients wrt fake.
                    for param in discriminator.parameters():
                        param.requires_grad_(False)
                    gen_optimizer.zero_grad(set_to_none=True)
                    logits_fake_for_g = discriminator(l, pred)
                    loss_g, _, _ = generator_objective(logits_fake_for_g, pred, ab, cfg['lambda_l1'])
                    loss_g.backward()
                    gen_optimizer.step()
                    for param in discriminator.parameters():
                        param.requires_grad_(True)
                    disc_loss += float(loss_d.detach())
                train_loss += float(loss_g.detach()); n_batches += 1
            vals, sample = validation_epoch(generator, val_loader, device)
            mlflow.log_metric('train/generator_loss', train_loss / n_batches, step=epoch)
            if discriminator is not None:
                mlflow.log_metric('train/discriminator_loss', disc_loss / n_batches, step=epoch)
            for key, value in vals.items():
                if np.isfinite(value):
                    mlflow.log_metric('validation/' + key, value, step=epoch)
            print(f"Epoch {epoch} | train_loss={train_loss/n_batches:.4f} | "
                  f"val_mae_ab={vals['mae_ab']:.4f} | val_deltaE00={vals['delta_e00']:.2f}")
            # Selection is based only on internal validation, NEVER official test.
            if vals['mae_ab'] < best_value:
                best_value, best_metrics, best_epoch, stale = vals['mae_ab'], vals, epoch, 0
                saved = {'generator': generator.state_dict(), 'base_channels': int(cfg['base_channels']),
                         'model': cfg['model'], 'image_size': int(cfg['image_size']),
                         'epoch': epoch, 'validation': vals}
                temp_path = checkpoint.with_suffix('.tmp')
                torch.save(saved, temp_path); temp_path.replace(checkpoint)
                if sample is not None:
                    figure = save_examples(*sample, Path('reports/figures') / f"{cfg['model']}_{'smoke' if smoke else 'best'}.png")
                    mlflow.log_artifact(str(figure), artifact_path='visualizations')
            else:
                stale += 1
            if stale >= int(cfg.get('early_stopping_patience', 9999)):
                print(f'Early stopping after epoch {epoch}'); break
        summary = {'model': cfg['model'], 'run_id': active_run.info.run_id,
                   'checkpoint': str(checkpoint), 'best_epoch': best_epoch,
                   'selection_metric': 'validation/mae_ab', 'validation': best_metrics,
                   'n_train': len(training), 'n_validation': len(validation),
                   'mode': 'smoke' if smoke else 'full', 'device': str(device)}
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        mlflow.log_artifact(str(report_path), artifact_path='metrics')
        mlflow.log_artifact(str(checkpoint), artifact_path='checkpoints')
        mlflow.log_metric('best/val_mae_ab', best_value)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Train U-Net baseline or Pix2Pix on COCO CIELAB')
    parser.add_argument('--config', default='configs/unet.yaml')
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--validation-limit', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--image-size', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--base-channels', type=int)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    print(json.dumps(train(a.config, train_limit=a.train_limit,
             validation_limit=a.validation_limit, epochs=a.epochs, image_size=a.image_size,
             batch_size=a.batch_size, base_channels=a.base_channels, smoke=a.smoke),
             indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
