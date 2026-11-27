import csv

from PIL import Image
import pytest

from src.data.duplicates import audit, fingerprint


def test_decoded_duplicate_across_different_encodings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = tmp_path / 'a.png', tmp_path / 'b.bmp'
    Image.new('RGB', (20, 30), (20, 80, 150)).save(a)
    Image.new('RGB', (20, 30), (20, 80, 150)).save(b)
    fa, fb = fingerprint(a), fingerprint(b)
    assert fa[0] != fb[0] and fa[1] == fb[1]
    manifests = tmp_path / 'data/processed/manifests'
    manifests.mkdir(parents=True)
    for split, path in [('train', a), ('validation', b), ('test', a)]:
        with (manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['image_path']); writer.writerow([str(path)])
    result = audit(tmp_path / 'audit')
    assert result['cross_split_exact']['decoded_rgb']
    assert {item['split'] for item in result['cross_split_exact']['decoded_rgb'][0]} == {'train', 'validation', 'test'}
    assert not result['errors']
    with pytest.raises(FileExistsError):
        audit(tmp_path / 'audit')
    assert a.exists() and b.exists()
