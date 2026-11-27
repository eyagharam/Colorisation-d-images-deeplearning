"""Read-only content audit across the three fixed splits; resumable SQLite cache.

Near duplicates are candidates (64-bit dHash distance <=1), not exclusions.
No files or manifests are changed, including in the reserved test split.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def fingerprint(path):
    with path.open('rb') as stream:
        binary = hashlib.file_digest(stream, 'sha256').hexdigest()
    with Image.open(path) as source:
        fmt = source.format
        rgb = ImageOps.exif_transpose(source).convert('RGB')
        digest = hashlib.sha256(f'{rgb.size}'.encode() + rgb.tobytes()).hexdigest()
        thumb = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
        bits = thumb[:, 1:] > thumb[:, :-1]
        dhash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    return binary, digest, f'{dhash:016x}', fmt


def audit(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'summary.json'
    if report_path.exists():
        raise FileExistsError('Existing duplicate report preserved; choose a new directory')
    db = sqlite3.connect(output / 'fingerprints.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS images (path TEXT, split TEXT, size INTEGER, '
               'mtime INTEGER, binary TEXT, pixels TEXT, dhash TEXT, format TEXT, PRIMARY KEY(path,split))')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, sha256 TEXT)')
    counts, manifests, errors = {}, {}, []
    for split in ('train', 'validation', 'test'):
        manifest = Path(f'data/processed/manifests/{split}.csv')
        manifests[split] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        previous = db.execute('SELECT sha256 FROM metadata WHERE name=?', (split,)).fetchone()
        if previous is not None and previous[0] != manifests[split]:
            raise ValueError('Manifest changed since cached audit; choose a new audit directory')
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (split, manifests[split]))
        with manifest.open(newline='', encoding='utf-8') as stream:
            paths = [Path(row['image_path']) for row in csv.DictReader(stream)]
        counts[split] = len(paths)
        for index, path in enumerate(paths):
            try:
                stat = path.stat()
                cached = db.execute('SELECT size,mtime,split FROM images WHERE path=? AND split=?',
                                    (str(path), split)).fetchone()
                if cached != (stat.st_size, stat.st_mtime_ns, split):
                    binary, pixels, dhash, fmt = fingerprint(path)
                    db.execute('INSERT OR REPLACE INTO images VALUES (?,?,?,?,?,?,?,?)',
                               (str(path), split, stat.st_size, stat.st_mtime_ns, binary, pixels, dhash, fmt))
            except (OSError, ValueError) as exc:
                errors.append({'path': str(path), 'error': str(exc)})
            if (index + 1) % 1000 == 0:
                db.commit(); print(f'{split}: {index + 1}/{len(paths)}', flush=True)
        db.commit()
    rows = db.execute('SELECT path,split,binary,pixels,dhash,format FROM images').fetchall()
    exact = {}
    for column, label in ((2, 'binary'), (3, 'decoded_rgb')):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[column]].append({'path': row[0], 'split': row[1]})
        exact[label] = [items for items in grouped.values()
                        if len({item['split'] for item in items}) > 1]
    indexed, candidates, pair_count = defaultdict(list), [], 0
    for row in rows:
        value = int(row[4], 16)
        for other_hash in (value, *(value ^ (1 << bit) for bit in range(64))):
            for other in indexed.get(other_hash, ()):
                if row[1] != other[1] and row[3] != other[3]:
                    pair_count += 1
                    if len(candidates) < 1000:
                        candidates.append({'left': row[0], 'left_split': row[1],
                                           'right': other[0], 'right_split': other[1],
                                           'hamming': (value ^ other_hash).bit_count()})
        indexed[value].append(row)
    report = {'counts': counts, 'manifest_sha256': manifests, 'errors': errors,
              'cross_split_exact': exact, 'near_candidate_count': pair_count,
              'near_candidates_first_1000': candidates,
              'non_jpeg': [{'path': row[0], 'split': row[1], 'format': row[5]}
                           for row in rows if row[5] != 'JPEG'],
              'policy': 'No exclusions or split changes. Exact and near candidates require review.',
              'limitations': 'dHash radius 1 only; false positives possible, not exhaustive similarity search.'}
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    db.close()
    print(json.dumps({k: v for k, v in report.items() if k not in ('cross_split_exact', 'near_candidates_first_1000')}, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    audit(p.parse_args().output)


if __name__ == '__main__':
    main()
