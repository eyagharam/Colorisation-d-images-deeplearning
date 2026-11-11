import csv

import pytest
from PIL import Image

from src.data.splits import make_splits


def _images(folder, n, start=0):
    folder.mkdir(parents=True)
    for i in range(start, start + n):
        Image.new("RGB", (12, 14), (i % 255, 50, 120)).save(folder / f"{i:012d}.jpg")


def test_reproducible_disjoint_splits(tmp_path):
    tr, te = tmp_path / "train2017", tmp_path / "val2017"
    _images(tr, 20)
    _images(te, 5, start=100)
    a = make_splits(tr, te, tmp_path / "run_a", seed=42, validation_fraction=0.2)
    b = make_splits(tr, te, tmp_path / "run_b", seed=42, validation_fraction=0.2)
    assert a == b
    assert (a["train"], a["validation"], a["test"]) == (16, 4, 5)
    all_sets = []
    for split in ("train", "validation", "test"):
        paths = []
        for location in ("run_a", "run_b"):
            with (tmp_path / location / f"{split}.csv").open(newline="") as f:
                current = [row["image_path"] for row in csv.DictReader(f)]
                paths.append(current)
        assert paths[0] == paths[1]
        all_sets.append(set(paths[0]))
    assert all_sets[0].isdisjoint(all_sets[1])
    assert all_sets[0].isdisjoint(all_sets[2])
    assert all_sets[1].isdisjoint(all_sets[2])


def test_split_rejects_missing_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_splits(tmp_path / "absent", tmp_path / "other", tmp_path / "out")
