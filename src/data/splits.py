"""Reproducible COCO 2017 data manifests.

Official train2017 is split into train and internal validation;
official val2017 is held OUT for final evaluation only.
No files are copied, keeping disk usage low.
"""

import argparse
import csv
import json
import random
from pathlib import Path


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing COCO folder: {folder.resolve()}")
    files = sorted(p for p in folder.rglob("*.jpg") if p.is_file())
    if not files:
        raise ValueError(f"No JPEG files in {folder.resolve()}")
    return files


def make_splits(
    train_dir: Path,
    test_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.10,
) -> dict:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    train_files = image_files(train_dir)
    test_files = image_files(test_dir)
    train_names = {p.name for p in train_files}
    test_names = {p.name for p in test_files}
    if len(train_names) != len(train_files) or len(test_names) != len(test_files):
        raise ValueError("Duplicate JPEG basenames found inside a split folder")
    if train_names & test_names:
        raise ValueError("Overlapping image IDs between train2017 and val2017")
    rng = random.Random(seed)
    rng.shuffle(train_files)
    n_val = round(len(train_files) * validation_fraction)
    if n_val < 1 or n_val >= len(train_files):
        raise ValueError("Not enough images to create train and validation subsets")
    grouped = {
        "train": train_files[n_val:],
        "validation": train_files[:n_val],
        "test": test_files,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, paths in grouped.items():
        with (output_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path"])
            for p in paths:
                absolute = p.resolve()
                try:
                    portable = absolute.relative_to(Path.cwd().resolve()).as_posix()
                except ValueError:
                    portable = absolute.as_posix()
                writer.writerow([portable])
    summary = {
        "dataset": "COCO 2017",
        "seed": seed,
        "validation_fraction_from_train": validation_fraction,
        "train": len(grouped["train"]),
        "validation": len(grouped["validation"]),
        "test": len(grouped["test"]),
        "test_policy": "official val2017; never used to tune models",
        "note": "Paths under project root are saved relative to the repository for portability",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible COCO splits")
    parser.add_argument("--train-dir", type=Path, default=Path("data/raw/coco2017/train2017"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/raw/coco2017/val2017"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/manifests"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    args = parser.parse_args()
    summary = make_splits(
        args.train_dir, args.test_dir, args.output_dir,
        seed=args.seed, validation_fraction=args.val_fraction,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
