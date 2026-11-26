"""Non-destructive COCO image folder audit.

Example: python -m src.data.audit --input-dir data/raw/coco2017/train2017
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def audit_folder(folder: Path, limit: int | None = None, *,
                 decode_pixels: bool = False, progress_every: int = 0) -> dict:
    """Verify image structure and optionally decode pixels, one image at a time."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder missing: {folder.resolve()}")
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"No images found in {folder.resolve()}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    if progress_every < 0:
        raise ValueError("progress_every must be >= 0")
    chosen = paths[:limit] if limit is not None else paths
    dims = Counter()
    formats = Counter()
    invalid = []
    for index, path in enumerate(chosen, start=1):
        try:
            with Image.open(path) as im:
                size = f"{im.width}x{im.height}"
                image_format = im.format or "unknown"
                im.verify()
            if decode_pixels:
                # verify() does not decode JPEG pixels; reopen after verification.
                with Image.open(path) as im:
                    im.load()
            dims[size] += 1
            formats[image_format] += 1
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            invalid.append({"file": str(path.as_posix()), "error": str(exc)})
        if progress_every and index % progress_every == 0:
            print(f"Checked {index}/{len(chosen)} images; invalid: {len(invalid)}", flush=True)
    return {
        "folder": str(folder.as_posix()),
        "files_found": len(paths),
        "files_checked": len(chosen),
        "valid_checked": len(chosen) - len(invalid),
        "invalid_count": len(invalid),
        "invalid_checked": invalid,
        "pixel_decoding": decode_pixels,
        "formats": dict(formats),
        "most_common_sizes": [{"size": key, "count": value} for key, value in dims.most_common(10)],
        "note": ("Structure verification and complete pixel decoding; no files modified"
                 if decode_pixels else "Structure verification only; pixels not fully decoded"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO image integrity audit")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/data/audit.json"))
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test first N files")
    parser.add_argument("--decode-pixels", action="store_true", help="Fully decode each image")
    parser.add_argument("--progress-every", type=int, default=1000,
                        help="Print progress every N images; 0 disables progress")
    args = parser.parse_args()
    report = audit_folder(args.input_dir, args.limit, decode_pixels=args.decode_pixels,
                          progress_every=args.progress_every)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "invalid_checked"}, indent=2))
    print(f"Audit saved to {args.output}")
    if report['invalid_count']:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
