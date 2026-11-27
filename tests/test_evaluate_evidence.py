import csv
import hashlib

import pytest
import torch

from src.models.architecture import UNetGenerator
from src.models.evaluate import evaluate


def test_evaluate_provenance_and_output_protection(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.chdir(tmp_path)
    manifests = tmp_path / 'data/processed/manifests'
    manifests.mkdir(parents=True)
    image = tmp_path / 'image.png'
    Image.new('RGB', (80, 90), (120, 60, 30)).save(image)
    manifest = manifests / 'validation.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['image_path']); writer.writerow([str(image)])
    model = UNetGenerator(2)
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'generator': model.state_dict(), 'base_channels': 2,
                'image_size': 64, 'model': 'unet', 'epoch': 1}, checkpoint)
    output = tmp_path / 'result.json'
    result = evaluate(checkpoint, output=output, save_figure=False)
    assert result['n_images'] == 1
    assert result['checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert result['manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate(checkpoint, output=output, save_figure=False)
    assert output.read_bytes() == before
    reviewed = tmp_path / 'reviewed'
    reviewed.mkdir()
    (reviewed / 'validation.csv').write_bytes(manifest.read_bytes())
    result = evaluate(checkpoint, output=tmp_path / 'reviewed_result.json', save_figure=False,
                      manifest=reviewed / 'validation.csv')
    assert result['manifest'] == str(reviewed / 'validation.csv')
    with pytest.raises(ValueError, match='basename'):
        evaluate(checkpoint, manifest=reviewed / 'test.csv')
