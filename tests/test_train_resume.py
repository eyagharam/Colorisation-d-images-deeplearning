"""A split CPU run must match uninterrupted optimization, including GAN state."""
from contextlib import contextmanager
import csv
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from src.models.train import load_resume_state, train


class LocalTracking:
    """Keep these training tests independent of a user's MLflow database."""

    def __init__(self):
        self.count = 0
        self.tags = []

    def set_tracking_uri(self, *args):
        pass

    def set_experiment(self, *args):
        pass

    @contextmanager
    def start_run(self, **kwargs):
        self.count += 1
        yield SimpleNamespace(info=SimpleNamespace(run_id=f'test-{self.count}'))

    def log_params(self, *args):
        pass

    def set_tags(self, tags):
        self.tags.append(tags)

    def log_metric(self, *args, **kwargs):
        pass

    def log_artifact(self, *args, **kwargs):
        pass


def assert_states_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_states_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_states_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('model_name,chroma_weight,warmstart,architecture', [
    ('unet', 0.0, False, 'unet'), ('pix2pix', 0.0, False, 'unet'), ('unet', 2.0, False, 'unet'),
    ('pix2pix', 0.0, True, 'unet'), ('unet', 0.0, False, 'resnet18_unet'),
])
def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch, model_name, chroma_weight, warmstart,
                                             architecture):
    if architecture == 'resnet18_unet':
        pytest.importorskip('torchvision')
    monkeypatch.chdir(tmp_path)
    tracking = LocalTracking()
    monkeypatch.setitem(sys.modules, 'mlflow', tracking)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        manifest_dir = tmp_path / 'data/processed/manifests'
        manifest_dir.mkdir(parents=True)
        rng = np.random.default_rng(42)
        for split, count in [('train', 4), ('validation', 2)]:
            with (manifest_dir / f'{split}.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['image_path'])
                for i in range(count):
                    path = tmp_path / f'{split}_{i}.png'
                    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype='uint8')).save(path)
                    writer.writerow([str(path)])

        cfg = dict(model=model_name, experiment='resume-test', mode='pilot', seed=42,
                   image_size=64, base_channels=2, batch_size=2, epochs=2,
                   learning_rate=0.0002, num_workers=0, max_train_samples=4,
                   max_validation_samples=2, early_stopping_patience=5,
                   lambda_l1=100.0, spectral_norm=False, save_figures=False,
                   chroma_weight=chroma_weight, chroma_scale=40.0)
        if architecture == 'resnet18_unet':
            cfg.update(generator_arch=architecture, freeze_encoder=True, pretrained_encoder=False,
                       output_init='neutral')
        if warmstart:
            from src.models.architecture import UNetGenerator
            source = tmp_path / 'initial_unet.pt'
            torch.save({'generator': UNetGenerator(2).state_dict(), 'model': 'unet',
                        'base_channels': 2, 'image_size': 64, 'epoch': 7}, source)
            cfg['init_generator'] = str(source)

        def configure(name, epochs):
            current = dict(cfg, epochs=epochs,
                           checkpoint=str(tmp_path / f'{name}_best.pt'),
                           last_checkpoint=str(tmp_path / f'{name}_last.pt'),
                           report=str(tmp_path / f'{name}.json'))
            path = tmp_path / f'{name}.yaml'
            path.write_text(yaml.safe_dump(current), encoding='utf-8')
            return path, current

        full_path, full_cfg = configure('continuous', 2)
        train(full_path)
        split_path, _ = configure('split', 1)
        first = train(split_path)
        split_path, split_cfg = configure('split', 2)
        resumed = train(split_path, resume=split_cfg['last_checkpoint'])
        full = torch.load(full_cfg['last_checkpoint'], weights_only=True)
        split = torch.load(split_cfg['last_checkpoint'], weights_only=True)
        for key in ('generator', 'gen_optimizer', 'discriminator', 'disc_optimizer',
                    'best_value', 'best_metrics', 'best_epoch', 'stale', 'rng', 'initialization'):
            assert_states_equal(full[key], split[key])
        assert resumed['last_epoch'] == 2
        assert resumed['resumed_from_run'] == first['run_id']
        assert any(t.get('resumed_from_epoch') == 1 for t in tracking.tags)
        if warmstart:
            assert resumed['initialization'] == first['initialization']
            assert full['initialization']['source_epoch'] == 7
            with pytest.raises(ValueError, match='init_generator'):
                load_resume_state(split_cfg['last_checkpoint'],
                                  dict(split_cfg, epochs=3, init_generator='other.pt'), split['manifests'])

        # Refuse silent overwrites, incompatible settings and changed manifests.
        with pytest.raises(FileExistsError, match='Outputs already exist'):
            train(split_path)
        extended = dict(split_cfg, epochs=3)
        if architecture == 'resnet18_unet':
            for key, value in [('generator_arch', 'unet'), ('freeze_encoder', False),
                               ('pretrained_encoder', True), ('encoder_weights', 'other.pth'),
                               ('output_init', 'default')]:
                with pytest.raises(ValueError, match=key):
                    load_resume_state(split_cfg['last_checkpoint'], dict(extended, **{key: value}),
                                      split['manifests'])
        with pytest.raises(ValueError, match='batch_size'):
            load_resume_state(split_cfg['last_checkpoint'], dict(extended, batch_size=4),
                              split['manifests'])
        with pytest.raises(ValueError, match='chroma_weight'):
            load_resume_state(split_cfg['last_checkpoint'],
                              dict(extended, chroma_weight=chroma_weight + 1.0),
                              split['manifests'])
        with pytest.raises(ValueError, match='manifests changed'):
            load_resume_state(split_cfg['last_checkpoint'], extended, {})
        with pytest.raises(ValueError, match='last checkpoint'):
            load_resume_state(split_cfg['checkpoint'], extended, split['manifests'])
        with pytest.raises(ValueError, match='epoch limit'):
            load_resume_state(split_cfg['last_checkpoint'], split_cfg, split['manifests'])
    finally:
        torch.set_num_threads(threads)
