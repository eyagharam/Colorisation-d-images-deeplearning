"""Consistent SQLite snapshot and artifact copy to a fresh backup destination."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def backup(target):
    target = Path(target)
    if target.exists():
        raise FileExistsError('Backup destination exists; no overwrite')
    if not Path('mlflow.db').is_file():
        raise FileNotFoundError('Local MLflow database missing')
    # Never copy a source into itself or recurse through user symlinks.
    for source in (Path('mlruns'), Path('mlartifacts')):
        if source.exists():
            if target.resolve().is_relative_to(source.resolve()):
                raise ValueError('Backup destination is inside the source artifacts')
            if any(p.is_symlink() for p in source.rglob('*')):
                raise ValueError('Artifact symlink requires explicit review before backup')
    target.mkdir(parents=True)
    with sqlite3.connect('file:mlflow.db?mode=ro', uri=True) as source:
        with sqlite3.connect(target / 'mlflow.db') as destination:
            source.backup(destination)
    for name in ('mlruns', 'mlartifacts'):
        if Path(name).is_dir():
            print('Copying', name, flush=True)
            shutil.copytree(name, target / name)
    files = []
    for path in target.rglob('*'):
        if path.is_file():
            with path.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            files.append({'path': path.relative_to(target).as_posix(), 'bytes': path.stat().st_size, 'sha256': checksum})
    report = {'target': str(target), 'files': files,
              'total_bytes': sum(f['bytes'] for f in files),
              'restore_note': 'Restore artifact directories alongside the DB at their original project path. '
                              'Absolute Windows artifact URIs are not rewritten. F: backup is not off-site.'}
    (target / 'backup_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', required=True)
    backup(p.parse_args().target)
