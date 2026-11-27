import hashlib

import pytest
import torch

from src.models.architecture import UNetGenerator
from src.models.train import initialize_generator


def test_warmstart_copies_weights_without_consuming_randomness(tmp_path):
    with torch.random.fork_rng():
        source = UNetGenerator(2)
        target = UNetGenerator(2)
        path = tmp_path / 'unet.pt'
        torch.save({'generator': source.state_dict(), 'model': 'unet',
                    'image_size': 64, 'base_channels': 2, 'epoch': 7}, path)
        cfg = dict(model='pix2pix', image_size=64, base_channels=2)
        before = torch.get_rng_state().clone()
        provenance = initialize_generator(target, path, cfg)
        assert torch.equal(before, torch.get_rng_state())
        for name, value in source.state_dict().items():
            assert torch.equal(value, target.state_dict()[name])
        assert provenance['source_epoch'] == 7
        assert provenance['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        for change in [dict(image_size=128), dict(base_channels=4), dict(model='unet')]:
            with pytest.raises(ValueError):
                initialize_generator(target, path, dict(cfg, **change))
