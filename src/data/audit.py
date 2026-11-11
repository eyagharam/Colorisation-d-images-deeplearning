"""Non-destructive COCO image folder audit.

Example: python -m src.data.audit --input-dir data/raw/coco2017/train2017
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def audit_folder(folder: Path, limit: int | None = None) -> dict:
    """Read headers, verify JPEG decodability and summarize image dimensions."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder missing: {folder.resolve()}")
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"No images found in {folder.resolve()}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    chosen = paths[:limit] if limit is not None else paths
    dims = Counter()
    formats = Counter()
    invalid = []
    for path in chosen:
        try:
            with Image.open(path) as im:
                dims[f"{im.width}x{im.height}"] += 1
                formats[im.format or "unknown"] += 1
                im.verify()
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            invalid.append({"file": str(path.as_posix()), "error": str(exc)})
    return {
        "folder": str(folder.as_posix()),
        "files_found": len(paths),
        "files_checked": len(chosen),
        "valid_checked": len(chosen) - len(invalid),
        "invalid_checked": invalid,
        "formats": dict(formats),
        "most_common_sizes": [{"size": key, "count": value} for key, value in dims.most_common(10)],
        "note": "verify() validates file integrity, but full pixel decoding will be added to deep QA",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO image integrity audit")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/data/audit.json"))
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test first N files")
    args = parser.parse_args()
    report = audit_folder(args.input_dir, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "invalid_checked"}, indent=2))
    print(f"Audit saved to {args.output}")


if __name__ == "__main__":
    main()
