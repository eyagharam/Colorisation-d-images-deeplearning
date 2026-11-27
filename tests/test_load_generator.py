import pytest
import torch

from src.models.architecture import UNetGenerator
from src.models.train import load_generator


def test_last_snapshot_metadata_and_weights_are_loaded_without_fabricated_scores(tmp_path):
    with torch.random.fork_rng():
        source = UNetGenerator(2)
        snapshot = {'generator': source.state_dict(), 'epoch': 4, 'best_epoch': 1,
                    'best_metrics': {'mae_ab': 0.07},
                    'config': {'base_channels': 2, 'image_size': 64, 'model': 'pix2pix'}}
        path = tmp_path / 'last.pt'
        torch.save(snapshot, path)
        loaded, metadata = load_generator(path)
        assert metadata['epoch'] == 4 and metadata['best_epoch'] == 1
        assert metadata['model'] == 'pix2pix' and metadata['image_size'] == 64
        assert 'validation' not in metadata
        assert not loaded.training
        for name, value in source.state_dict().items():
            assert torch.equal(value, loaded.state_dict()[name])
        del snapshot['config']['image_size']
        torch.save(snapshot, path)
        with pytest.raises(ValueError, match='image_size'):
            load_generator(path)
