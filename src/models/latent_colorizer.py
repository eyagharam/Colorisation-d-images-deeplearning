"""Experimental conditional VAE residual on a frozen colorizer, not a saturation filter."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.dataset import CocoLabDataset
from src.models.architecture import build_generator
from src.models.train import load_generator, set_seed


class LatentColorizer(nn.Module):
    def __init__(self, base, latent_dim=8):
        super().__init__()
        self.base, self.latent_dim = base, latent_dim
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.posterior = nn.Sequential(nn.Conv2d(5, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(), nn.Linear(32 * 16, latent_dim * 2))
        self.residual = nn.Sequential(nn.Conv2d(3 + latent_dim, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 2, 3, padding=1), nn.Tanh())
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def encode(self, lightness, target, baseline):
        return self.posterior(torch.cat((lightness, target, baseline), 1)).chunk(2, dim=1)

    def decode(self, lightness, baseline, z):
        condition = F.interpolate(torch.cat((lightness, baseline), 1), size=(8, 8), mode='bilinear', align_corners=False)
        latent = z[:, :, None, None].expand(-1, -1, 8, 8)
        residual = self.residual(torch.cat((condition, latent), 1))
        residual = F.interpolate(residual, size=lightness.shape[-2:], mode='bilinear', align_corners=False)
        return torch.clamp(baseline + 0.25 * residual, -1, 1)

    def forward(self, lightness, z):
        return self.decode(lightness, self.base(lightness), z)


def load_latent(path):
    snapshot = torch.load(path, map_location='cpu', weights_only=True)
    model = LatentColorizer(build_generator(snapshot['base_config']), snapshot['latent_dim'])
    model.load_state_dict(snapshot['state_dict'])
    return model.eval(), snapshot


def train_latent(base_checkpoint, output, *, epochs=5, train_limit=8192, validation_limit=256):
    import mlflow
    output = Path(output)
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Latent checkpoint exists; no overwrite')
    torch.set_num_threads(1); set_seed(42)
    base, meta = load_generator(base_checkpoint)
    cfg = {k: meta[k] for k in ('model', 'image_size', 'base_channels', 'generator_arch',
                                'freeze_encoder', 'pretrained_encoder', 'output_init') if k in meta}
    model = LatentColorizer(base).train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    initial = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in parameters)).hexdigest()
    optimizer = torch.optim.Adam(parameters, lr=0.0002)
    training = CocoLabDataset('data/processed/manifests/train.csv', size=meta['image_size'], augment=True, limit=train_limit)
    validation = CocoLabDataset('data/processed/manifests/validation.csv', size=meta['image_size'], limit=validation_limit)
    loader = DataLoader(training, batch_size=2, num_workers=0, shuffle=True)
    mlflow.set_tracking_uri('sqlite:///mlflow.db'); mlflow.set_experiment('colorization_latent_cvae_residual')
    best, chosen = float('inf'), None
    with mlflow.start_run() as run:
        mlflow.log_params({'epochs': epochs, 'n_train': len(training), 'n_validation': len(validation),
                          'latent_dim': 8, 'beta_kl': 0.001, 'base_frozen': True, 'seed': 42})
        for epoch in range(1, epochs + 1):
            model.train(); losses = []
            for lightness, target in loader:
                with torch.no_grad():
                    baseline = model.base(lightness)
                mu, logvar = model.encode(lightness, target, baseline)
                logvar = logvar.clamp(-10, 10)
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
                prediction = model.decode(lightness, baseline, z)
                kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
                loss = F.l1_loss(prediction, target) + 0.001 * kl
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                losses.append(float(loss.detach()))
            model.eval(); scores, diversity = [], []
            rng = torch.Generator().manual_seed(42)
            with torch.inference_mode():
                for lightness, target in validation:
                    lightness, target = lightness[None], target[None]
                    baseline = model.base(lightness)
                    neutral = model.decode(lightness, baseline, torch.zeros(1, 8))
                    first = model.decode(lightness, baseline, torch.randn(1, 8, generator=rng))
                    second = model.decode(lightness, baseline, torch.randn(1, 8, generator=rng))
                    scores.append(float(F.l1_loss(neutral, target)))
                    diversity.append(float((first - second).abs().mean()))
            metrics = {'prior_zero_mae_ab': float(np.mean(scores)),
                       'prior_sample_mean_abs_ab_difference': float(np.mean(diversity)),
                       'train_elbo_l1_beta_kl': float(np.mean(losses))}
            mlflow.log_metrics(metrics, step=epoch)
            print(f'CVAE epoch {epoch}/{epochs}: {metrics}', flush=True)
            if metrics['prior_zero_mae_ab'] < best:
                best = metrics['prior_zero_mae_ab']; output.parent.mkdir(parents=True, exist_ok=True)
                chosen = {'state_dict': model.state_dict(), 'base_config': cfg, 'latent_dim': 8,
                          'epoch': epoch, 'validation': metrics, 'run_id': run.info.run_id,
                          'n_train': len(training), 'n_validation': len(validation), 'budget_epochs': epochs,
                          'base_checkpoint': str(base_checkpoint), 'base_sha256': hashlib.sha256(Path(base_checkpoint).read_bytes()).hexdigest(),
                          'initial_trainable_sha256': initial,
                          'trained_trainable_sha256': hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in parameters)).hexdigest(),
                          'role': 'experimental conditional VAE residual; no professional quality claim'}
                torch.save(chosen, output)
        mlflow.log_artifact(str(output), 'checkpoints')
    result = {k: v for k, v in chosen.items() if k not in ('state_dict', 'base_config')}
    output.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def export_latent(checkpoint, output):
    import onnxruntime as ort
    output = Path(output)
    if output.parent.exists():
        raise FileExistsError('Choose a fresh latent export directory')
    model, snapshot = load_latent(checkpoint)
    if (snapshot['initial_trainable_sha256'] == snapshot['trained_trainable_sha256'] or
            snapshot['validation']['prior_sample_mean_abs_ab_difference'] < 1e-5):
        raise ValueError('No demonstrated learned latent variation; export refused')
    size, dim = snapshot['base_config']['image_size'], snapshot['latent_dim']
    torch.set_num_threads(1)
    lightness = torch.linspace(-1, 1, size * size).reshape(1, 1, size, size)
    z = torch.zeros(1, dim)
    output.parent.mkdir(parents=True)
    torch.onnx.export(model, (lightness, z), str(output), input_names=['L', 'z'], output_names=['ab'],
                      opset_version=17, dynamo=False)
    options = ort.SessionOptions(); options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(output), sess_options=options, providers=['CPUExecutionProvider'])
    maximum = 0.0
    with torch.inference_mode():
        for value in (torch.zeros_like(z), torch.ones_like(z), -torch.ones_like(z)):
            expected = model(lightness, value).numpy()
            actual = session.run(None, {'L': lightness.numpy(), 'z': value.numpy()})[0]
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    if maximum > 1e-4:
        raise ValueError('Latent ONNX parity failed')
    metadata = {'model_name': 'conditional_vae_residual', 'generator_arch': 'latent_residual',
                'model_version': f'latent-cvae-epoch{snapshot["epoch"]}', 'image_size': size,
                'latent_dim': dim, 'latent_available': True, 'max_abs_error': maximum,
                'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                'validation': snapshot['validation'], 'role': snapshot['role']}
    (output.parent / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['train', 'export'])
    p.add_argument('--base-checkpoint')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output')
    p.add_argument('--epochs', type=int, default=5)
    a = p.parse_args()
    if a.action == 'train':
        if not a.base_checkpoint or a.epochs < 1:
            p.error('Training requires a base checkpoint and positive epochs')
        result = train_latent(a.base_checkpoint, a.checkpoint, epochs=a.epochs)
    else:
        if not a.output:
            p.error('Export requires an output')
        result = export_latent(a.checkpoint, a.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
