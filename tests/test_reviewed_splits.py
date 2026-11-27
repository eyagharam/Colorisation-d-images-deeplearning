import csv
import json

import pytest

from src.data.reviewed_splits import build_reviewed, checksum


def test_reviewed_filter_keeps_training_and_false_positive(tmp_path):
    source = tmp_path / 'original'; source.mkdir()
    for split, paths in [('train', ['train/a.jpg']), ('validation', ['val/duplicate.jpg', 'val/different.jpg']),
                         ('test', ['test/near.jpg', 'test/other.jpg'])]:
        with (source / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['image_path']); writer.writerows([p] for p in paths)
    pairs = [{'left': 'val/duplicate.jpg', 'left_split': 'validation', 'right': 'train/a.jpg', 'right_split': 'train'},
             {'left': 'test/near.jpg', 'left_split': 'test', 'right': 'train/a.jpg', 'right_split': 'train'},
             {'left': 'val/different.jpg', 'left_split': 'validation', 'right': 'train/a.jpg', 'right_split': 'train'}]
    audit = tmp_path / 'audit.json'
    audit.write_text(json.dumps({'near_candidates_first_1000': pairs, 'near_candidate_count': 3,
        'cross_split_exact': {'decoded_rgb': []},
        'manifest_sha256': {s: checksum(source / f'{s}.csv') for s in ('train', 'validation', 'test')}}))
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({'audit_sha256': checksum(audit), 'decisions': [
        dict(p, decision='distinct_images' if i == 2 else 'duplicate_or_same_scene', reason='reviewed')
        for i, p in enumerate(pairs)]}))
    output = tmp_path / 'clean'
    result = build_reviewed(source, audit, review, output)
    assert result['counts'] == {'train': 1, 'validation': 1, 'test': 1}
    assert checksum(source / 'train.csv') == checksum(output / 'train.csv')
    assert 'different.jpg' in (output / 'validation.csv').read_text()
    with pytest.raises(FileExistsError):
        build_reviewed(source, audit, review, output)
    data = json.loads(review.read_text()); data['decisions'].pop(); review.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Every audited pair'):
        build_reviewed(source, audit, review, tmp_path / 'bad')
