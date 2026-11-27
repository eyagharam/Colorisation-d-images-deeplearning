import csv
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.models.architecture import UNetGenerator
from src.models.compare_quality import color_stats, compare, perceptual_distance, select_paths


def test_selection_is_independent_of_manifest_order_and_does_not_change_rng():
    paths = [Path(f'{i}.jpg') for i in range(20)]
    state = torch.get_rng_state()
    first = select_paths(paths, 8, 42)
    assert first == select_paths(list(reversed(paths)), 8, 42)
    assert first != select_paths(paths, 8, 43)
    assert len(set(first)) == 8
    assert torch.equal(state, torch.get_rng_state())
    with pytest.raises(ValueError, match='duplicate'):
        select_paths(paths + paths, 8, 42)
    with pytest.raises(ValueError, match='count'):
        select_paths(paths, 21, 42)


def test_chroma_stats_are_not_mistaken_for_color_accuracy():
    reference = np.zeros((2, 8, 8), dtype=np.float32)
    reference[0] = 0.25
    prediction = -reference
    stats = color_stats(prediction, reference)
    assert stats['chroma_prediction'] == stats['chroma_reference'] == 32.0
    assert stats['a_mean'] == -32.0
    assert stats['neutral_pixels_percent'] == 0


def test_perceptual_inputs_use_rgb_minus_one_to_one():
    def scorer(prediction, reference):
        assert prediction.shape == reference.shape == (1, 3, 8, 8)
        assert torch.all(prediction == -1) and torch.all(reference == 1)
        return torch.tensor([[[[0.25]]]])
    assert perceptual_distance(scorer, np.zeros((8, 8, 3), dtype=np.float32),
                               np.ones((8, 8, 3), dtype=np.float32)) == 0.25


def test_comparison_roundtrip_and_output_protection(tmp_path):
    manifest = tmp_path / 'validation.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_path'])
        for index in range(6):
            path = tmp_path / f'image_{index}.png'
            Image.new('RGB', (90, 70), (140 + index * 5, 60, 100)).save(path)
            writer.writerow([str(path)])
    checkpoints = []
    with torch.random.fork_rng():
        model = UNetGenerator(base_channels=2)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        for name in ('unet', 'pix2pix'):
            checkpoint = tmp_path / f'{name}.pt'
            torch.save({'generator': model.state_dict(), 'base_channels': 2,
                        'image_size': 64, 'model': name, 'epoch': 7}, checkpoint)
            checkpoints.append(checkpoint)
    output = tmp_path / 'comparison'
    result = compare(*checkpoints, output, count=5, gallery_count=5, manifest=manifest)
    assert result['n_images'] == result['gallery_images'] == 5
    assert len(result['galleries']) == 2
    for page in result['galleries']:
        with Image.open(output / page) as image:
            assert min(image.size) > 100
    with (output / 'per_image.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15 and len({row['image_path'] for row in rows}) == 5
    assert result['summary']['gray'] == result['summary']['unet']
    assert result['summary']['unet'] == result['summary']['pix2pix']
    assert result['summary']['unet']['chroma_ratio'] == 0
    with (output / 'visual_review.csv').open(newline='') as stream:
        reviews = list(csv.DictReader(stream))
    assert len(reviews) == 5
    assert all(row['pix2pix_plausibility_1_5'] == '' for row in reviews)
    candidate_output = tmp_path / 'with_candidate'
    extended = compare(*checkpoints, candidate_output, count=2, gallery_count=2,
                       manifest=manifest, candidate_checkpoint=checkpoints[0])
    assert extended['summary']['candidate'] == extended['summary']['unet']
    assert extended['checkpoints']['candidate']['model_family'] == 'unet'
    with (candidate_output / 'visual_review.csv').open(newline='') as stream:
        assert 'candidate_plausibility_1_5' in csv.DictReader(stream).fieldnames
    with pytest.raises(FileExistsError):
        compare(*checkpoints, output, count=5, gallery_count=5, manifest=manifest)
    with pytest.raises(ValueError, match='validation manifest'):
        compare(*checkpoints, tmp_path / 'forbidden', manifest=tmp_path / 'test.csv')
