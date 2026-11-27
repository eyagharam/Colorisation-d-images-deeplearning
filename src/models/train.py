"""Train independent U-Net baseline or conditional Pix2Pix with MLflow.

Run from project root: python -m src.models.train --config configs/unet.yaml
By default uses real COCO, full train and a validation subset for each epoch.
Use notebook smoke-mode overrides before launching expensive full training.
"""
from __future__ import annotations

import argparse
import hashlib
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
from src.models.architecture import PatchDiscriminator, build_generator
from src.models.losses import discriminator_objective, generator_objective, reconstruction_loss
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
    architecture = config.get('generator_arch', 'unet')
    if architecture not in {'unet', 'resnet18_unet'}:
        raise ValueError('generator_arch must be unet or resnet18_unet')
    for key in ('freeze_encoder', 'pretrained_encoder'):
        if key in config and not isinstance(config[key], bool):
            raise ValueError(f'{key} must be a YAML boolean')
    if config.get('pretrained_encoder') and architecture != 'resnet18_unet':
        raise ValueError('pretrained_encoder requires generator_arch=resnet18_unet')
    if config.get('output_init', 'default') not in {'default', 'neutral'}:
        raise ValueError('output_init must be default or neutral')
    if config.get('output_init', 'default') != 'default' and architecture != 'resnet18_unet':
        raise ValueError('output_init=neutral is restricted to generator_arch=resnet18_unet')
    weight = float(config.get('chroma_weight', 0.0))
    scale = float(config.get('chroma_scale', 40.0))
    if not np.isfinite(weight) or weight < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Use finite chroma_weight >= 0 and chroma_scale > 0')
    if weight and config['model'] != 'unet':
        raise ValueError('The chroma-weighted ablation is currently restricted to U-Net')
    return config


def generator_metadata(ckpt):
    # Last snapshots keep architecture metadata under config, unlike best snapshots.
    metadata = dict(ckpt)
    for key in ('base_channels', 'image_size', 'model'):
        if key not in metadata:
            metadata[key] = ckpt.get('config', {}).get(key)
        if metadata[key] is None:
            raise ValueError(f'Checkpoint is missing architecture metadata: {key}')
    config = ckpt.get('config', {})
    metadata['generator_arch'] = metadata.get('generator_arch', config.get('generator_arch', 'unet'))
    for key in ('freeze_encoder', 'pretrained_encoder', 'output_init'):
        if key not in metadata and key in config:
            metadata[key] = config[key]
    return metadata


def load_generator(checkpoint: str | Path, device: str | torch.device = 'cpu'):
    """Load only trusted local snapshots; no pretrained-weight download is performed."""
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    metadata = generator_metadata(ckpt)
    model = build_generator(metadata, initialize_pretrained=False)
    model.load_state_dict(ckpt['generator'])
    model.to(device).eval()
    # Never substitute best_metrics for validation of the last generator weights.
    return model, metadata


def initialize_generator(model: nn.Module, checkpoint: str | Path, cfg: dict) -> dict:
    """Copy U-Net tensors; leave the new optimizer and random state untouched."""
    if cfg['model'] != 'pix2pix':
        raise ValueError('init_generator is restricted to the Pix2Pix warm-start experiment')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    metadata = generator_metadata(state)
    if metadata['model'] != 'unet':
        raise ValueError('Warm-start source must be a U-Net checkpoint')
    if metadata['generator_arch'] != cfg.get('generator_arch', 'unet'):
        raise ValueError('Warm-start configuration differs: generator_arch')
    for key in ('image_size', 'base_channels'):
        if int(metadata[key]) != int(cfg[key]):
            raise ValueError(f'Warm-start configuration differs: {key}')
    model.load_state_dict(state['generator'], strict=True)
    with Path(checkpoint).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'checkpoint': str(checkpoint), 'sha256': digest,
            'source_epoch': state['epoch'], 'kind': 'unet_generator_weights_only'}


def load_resume_state(path: str | Path, cfg: dict, manifests: dict) -> dict:
    """Validate a locally produced training snapshot before restoring it."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    keys = ('epoch', 'config', 'generator', 'gen_optimizer', 'best_value',
            'best_metrics', 'best_epoch', 'stale', 'run_id')
    if not all(key in state for key in keys):
        raise ValueError('Resume requires a last checkpoint, not an inference/best checkpoint')
    compatible = ('model', 'image_size', 'base_channels', 'batch_size', 'seed',
                  'learning_rate', 'num_workers', 'max_train_samples',
                  'max_validation_samples', 'early_stopping_patience', 'lambda_l1',
                  'spectral_norm', 'overfit', 'disable_dropout', 'mode', 'init_generator')
    for key in compatible:
        if cfg.get(key) != state['config'].get(key):
            raise ValueError(f'Resume configuration differs: {key}')
    for key, default in (('chroma_weight', 0.0), ('chroma_scale', 40.0)):
        if float(cfg.get(key, default)) != float(state['config'].get(key, default)):
            raise ValueError(f'Resume configuration differs: {key}')
    for key, default in (('generator_arch', 'unet'), ('freeze_encoder', False),
                         ('pretrained_encoder', False), ('encoder_weights', None),
                         ('output_init', 'default')):
        if cfg.get(key, default) != state['config'].get(key, default):
            raise ValueError(f'Resume configuration differs: {key}')
    for key in ('checkpoint', 'last_checkpoint'):
        if Path(cfg[key]).resolve() != Path(state['config'][key]).resolve():
            raise ValueError(f'Resume output path differs: {key}')
    if state.get('manifests') is not None and state['manifests'] != manifests:
        raise ValueError('Dataset manifests changed since the saved epoch')
    if not Path(cfg['checkpoint']).is_file():
        raise FileNotFoundError('The associated best checkpoint must be preserved for resume')
    if int(state['epoch']) >= int(cfg['epochs']):
        raise ValueError('This checkpoint already reached the configured epoch limit')
    if state['stale'] >= int(cfg.get('early_stopping_patience', 9999)):
        raise ValueError('This checkpoint already reached early stopping')
    return state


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
          base_channels: int | None = None, smoke: bool = False,
          resume: str | Path | None = None) -> dict:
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
        if cfg.get('last_checkpoint'):
            last = Path(cfg['last_checkpoint'])
            cfg['last_checkpoint'] = str(last.with_name(last.stem + '_smoke' + last.suffix))
    if cfg['epochs'] < 1:
        raise ValueError('epochs must be >=1')
    if resume and not cfg.get('last_checkpoint'):
        raise ValueError('Configure last_checkpoint before resuming')
    if cfg.get('last_checkpoint'):
        paths = [Path(cfg[key]).resolve() for key in ('checkpoint', 'last_checkpoint', 'report')]
        if len(set(paths)) != len(paths):
            raise ValueError('Best checkpoint, last checkpoint and report need distinct paths')
        if resume and Path(resume).resolve() != paths[1]:
            raise ValueError('--resume must point to the configured last_checkpoint')
        if not resume and any(path.exists() for path in paths):
            raise FileExistsError('Outputs already exist; use --resume or choose new output paths')
    set_seed(int(cfg['seed']))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    overfit = bool(cfg.get('overfit', False))
    mode = 'overfit' if overfit else ('smoke' if smoke else cfg.get('mode', 'full'))

    training = CocoLabDataset(
        'data/processed/manifests/train.csv',
        size=int(cfg['image_size']),
        augment=not overfit,
        limit=cfg.get('max_train_samples'),
    )

    validation = CocoLabDataset(
        'data/processed/manifests/train.csv' if overfit
        else 'data/processed/manifests/validation.csv',
        size=int(cfg['image_size']),
        augment=False,
        limit=cfg.get('max_train_samples') if overfit
        else cfg.get('max_validation_samples'),
    )
    manifests = {
        str(dataset.manifest): hashlib.sha256(dataset.manifest.read_bytes()).hexdigest()
        for dataset in (training, validation)
    }
    kwargs = dict(num_workers=int(cfg['num_workers']), pin_memory=(device.type == 'cuda'))
    train_loader = DataLoader(training, batch_size=int(cfg['batch_size']),
                              shuffle=True, **kwargs)
    val_loader = DataLoader(validation, batch_size=int(cfg['batch_size']),
                            shuffle=False, **kwargs)
    generator = build_generator(
        cfg, initialize_pretrained=not resume and not cfg.get('init_generator')).to(device)
    if overfit and cfg.get('disable_dropout', False):
        for module in generator.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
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
    start_epoch = 1
    restored = None
    initialization = getattr(generator, 'encoder_initialization', None)
    if resume:
        restored = load_resume_state(resume, cfg, manifests)
        generator.load_state_dict(restored['generator'])
        gen_optimizer.load_state_dict(restored['gen_optimizer'])
        if discriminator is not None:
            discriminator.load_state_dict(restored['discriminator'])
            disc_optimizer.load_state_dict(restored['disc_optimizer'])
        best_value, best_metrics = restored['best_value'], restored['best_metrics']
        best_epoch, stale = restored['best_epoch'], restored['stale']
        initialization = restored.get('initialization')
        start_epoch = int(restored['epoch']) + 1
        print(f'Resuming at epoch {start_epoch}/{cfg["epochs"]}')
    elif cfg.get('init_generator'):
        initialization = initialize_generator(generator, cfg['init_generator'], cfg)
    summary = {}
    with mlflow.start_run(run_name=f"{cfg['model']}-{'smoke' if smoke else 'training'}") as active_run:
        mlflow.log_params({k: v for k, v in cfg.items() if v is not None and isinstance(v, (str, bool, int, float))})
        if initialization:
            tags = {'initialization_sha256': initialization['sha256'],
                    'initialization_kind': initialization['kind']}
            if 'source_epoch' in initialization:
                tags['initialization_epoch'] = str(initialization['source_epoch'])
            mlflow.set_tags(tags)
        mlflow.set_tags({'data': 'COCO2017', 'colorspace': 'CIELAB', 'mode': mode,
                         'model_family': cfg['model'],
                         'reconstruction_objective': (
                             'chroma_weighted_l1' if cfg.get('chroma_weight', 0.0) else 'l1'
                         )})
        if restored is not None:
            mlflow.set_tags({'resumed_from_run': restored['run_id'],
                             'resumed_from_epoch': restored['epoch']})
            if restored.get('rng') is not None:
                rng = restored['rng']
                random.setstate(rng['python'])
                numpy_state = rng['numpy']
                np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype='uint32'),
                                     *numpy_state[2:]))
                torch.set_rng_state(rng['torch'])
                if torch.cuda.is_available() and rng.get('cuda') is not None:
                    torch.cuda.set_rng_state_all(rng['cuda'])
            else:
                print('Older snapshot: random states unavailable; continuation may differ.')
        for epoch in range(start_epoch, cfg['epochs'] + 1):
            generator.train()
            if discriminator is not None:
                discriminator.train()
            train_loss = 0.0; disc_loss = 0.0; n_batches = 0
            for l, ab in tqdm(train_loader, desc=f"{cfg['model']} epoch {epoch}/{cfg['epochs']}", leave=False):
                l, ab = l.to(device), ab.to(device)
                pred = generator(l)
                if discriminator is None:
                    loss_g = reconstruction_loss(
                        pred, ab, float(cfg.get('chroma_weight', 0.0)),
                        float(cfg.get('chroma_scale', 40.0)),
                    )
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
                saved.update(generator_arch=cfg.get('generator_arch', 'unet'),
                             freeze_encoder=cfg.get('freeze_encoder', False),
                             pretrained_encoder=cfg.get('pretrained_encoder', False),
                             output_init=cfg.get('output_init', 'default'))
                if initialization:
                    saved['initialization'] = initialization
                temp_path = checkpoint.with_suffix('.tmp')
                torch.save(saved, temp_path); temp_path.replace(checkpoint)
                if sample is not None and cfg.get('save_figures', True):
                    figure_name = (
                        f'{checkpoint.stem}.png' if overfit
                        else f"{cfg['model']}_{'smoke' if smoke else 'best'}.png"
                    )
                    figure = save_examples(*sample, Path('reports/figures') / figure_name)
                    mlflow.log_artifact(str(figure), artifact_path='visualizations')
            else:
                stale += 1

            if cfg.get('last_checkpoint'):
                last_path = Path(cfg['last_checkpoint'])
                last_path.parent.mkdir(parents=True, exist_ok=True)
                state = {
                    'epoch': epoch,
                    'config': dict(cfg),
                    'run_id': active_run.info.run_id,
                    'generator': generator.state_dict(),
                    'gen_optimizer': gen_optimizer.state_dict(),
                    'discriminator': (
                        discriminator.state_dict()
                        if discriminator is not None else None
                    ),
                    'disc_optimizer': (
                        disc_optimizer.state_dict()
                        if disc_optimizer is not None else None
                    ),
                    'best_value': best_value,
                    'best_metrics': best_metrics,
                    'best_epoch': best_epoch,
                    'stale': stale,
                    'manifests': manifests,
                    'initialization': initialization,
                }
                numpy_state = np.random.get_state()
                state['rng'] = {
                    'python': random.getstate(),
                    'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                }
                temporary = last_path.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(last_path)

            if stale >= int(cfg.get('early_stopping_patience', 9999)):
                print(f'Early stopping after epoch {epoch}')
                break
        summary = {'model': cfg['model'], 'run_id': active_run.info.run_id,
                   'checkpoint': str(checkpoint), 'best_epoch': best_epoch,
                   'selection_metric': 'validation/mae_ab', 'validation': best_metrics,
                   'n_train': len(training), 'n_validation': len(validation),
                   'mode': mode, 'device': str(device)}
        summary['generator_arch'] = cfg.get('generator_arch', 'unet')
        summary['output_init'] = cfg.get('output_init', 'default')
        if initialization:
            summary['initialization'] = initialization
        if cfg.get('last_checkpoint'):
            summary.update(last_checkpoint=cfg['last_checkpoint'], last_epoch=epoch,
                           resumed_from_run=restored['run_id'] if restored else None)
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
    parser.add_argument('--resume', type=Path, help='Resume a trusted local last checkpoint')
    a = parser.parse_args()
    print(json.dumps(train(a.config, train_limit=a.train_limit,
             validation_limit=a.validation_limit, epochs=a.epochs, image_size=a.image_size,
             batch_size=a.batch_size, base_channels=a.base_channels, smoke=a.smoke, resume=a.resume),
             indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
