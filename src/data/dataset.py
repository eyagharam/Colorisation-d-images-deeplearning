"""Memory-safe lazy COCO 2017 paired L/ab dataset."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from src.data.color import rgb_to_normalized_lab


class CocoLabDataset(Dataset):
    """Read individual RGB images on demand; no duplicated grayscale images."""

    def __init__(self, manifest: str | Path, size: int = 256, augment: bool = False,
                 limit: int | None = None, root: str | Path = '.'):
        self.manifest = Path(manifest)
        self.root = Path(root).resolve()
        with self.manifest.open(newline='', encoding='utf-8') as handle:
            raw_paths = [Path(row['image_path']) for row in csv.DictReader(handle)]
        self.paths = [(p if p.is_absolute() else self.root / p) for p in raw_paths]
        if limit is not None:
            if limit < 1:
                raise ValueError('limit must be positive')
            self.paths = self.paths[:limit]
        if not self.paths:
            raise ValueError(f'Empty manifest: {manifest}')
        if size < 64 or size % 32:
            raise ValueError('size must be >=64 and divisible by 32')
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            # Shared geometry for L/ab: it is performed BEFORE splitting the channels.
            image = ImageOps.fit(image, (self.size, self.size), method=Image.Resampling.BICUBIC)
            if self.augment and random.random() < 0.5:
                image = ImageOps.mirror(image)
            rgb = np.asarray(image, dtype=np.float32) / 255.0
        l, ab = rgb_to_normalized_lab(rgb)
        return torch.from_numpy(l), torch.from_numpy(ab)
