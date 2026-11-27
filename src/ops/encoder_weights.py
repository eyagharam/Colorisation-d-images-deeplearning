"""Explicit preparation of official ResNet18 weights; no implicit download in training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch

URL = 'https://download.pytorch.org/models/resnet18-f37072fd.pth'
FILENAME = 'resnet18-f37072fd.pth'
SHA_PREFIX = 'f37072fd'


def verify_weights(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Encoder weights missing: {path}. Prepare the cache with '
            f'python -m src.ops.encoder_weights --cache-dir "{path.parent}" --download first.')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if not digest.startswith(SHA_PREFIX):
        raise ValueError('Encoder checksum differs from the official ResNet18 SHA256 prefix')
    return path, digest


def download_resumable(target, retries=3):
    """Resume a stable .part file, keeping it on interruption or integrity failure."""
    from filelock import FileLock
    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not curl:
        raise RuntimeError('curl is required for resumable transfers (built into Windows 11)')
    if retries < 0:
        raise ValueError('retries must be nonnegative')
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    # OS-backed lock: an abandoned process cannot leave the download locked forever.
    with FileLock(str(target) + '.download.lock', timeout=0):
        if target.exists():
            verify_weights(target)
            return
        for attempt in range(retries + 1):
            # Recover a fully downloaded file even if the previous process stopped
            # between verification and publication.
            valid = False
            if partial.is_file():
                try:
                    verify_weights(partial)
                    valid = True
                except ValueError:
                    pass
            if not valid:
                command = [curl, '--fail', '--location', '--continue-at', '-',
                           '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '60',
                           '--output', str(partial), URL]
                # A new invocation recalculates the offset from the bytes actually
                # written, even when the previous response ended prematurely.
                process = subprocess.Popen(command)
                try:
                    returncode = process.wait()
                except KeyboardInterrupt:
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    raise
                if returncode == 0 and partial.is_file():
                    try:
                        verify_weights(partial)
                        valid = True
                    except ValueError:
                        pass
            if valid:
                if target.exists():
                    raise FileExistsError(f'Cache target already exists: {target}; partial preserved')
                partial.rename(target)
                return
            if attempt < retries:
                time.sleep(2)
        size = partial.stat().st_size if partial.is_file() else 0
        raise RuntimeError(
            f'Download incomplete or invalid. Preserved {size} bytes at {partial}. '
            'Run the same command to resume. If checksum failures persist, use a new cache directory; '
            'do not disable checksum verification.')


def prepare(cache_dir, download=False, retries=3):
    target = Path(cache_dir) / FILENAME
    if not target.exists() and download:
        download_resumable(target, retries=retries)
    if not target.exists():
        partial = target.with_name(target.name + '.part')
        return {'available': False, 'path': str(target), 'url': URL,
                'partial_path': str(partial),
                'partial_bytes': partial.stat().st_size if partial.is_file() else 0,
                'note': 'Pass --download explicitly to fetch/resume approximately 45 MiB'}
    path, digest = verify_weights(target)
    return {'available': True, 'path': str(path), 'sha256': digest,
            'bytes': path.stat().st_size, 'url': URL}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path,
                        default=Path(torch.hub.get_dir()) / 'checkpoints')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--retries', type=int, default=3,
                        help='Automatic retries; partial bytes are retained between attempts')
    args = parser.parse_args()
    if args.retries < 0:
        parser.error('--retries must be nonnegative')
    try:
        print(json.dumps(prepare(args.cache_dir, args.download, args.retries), indent=2))
    except KeyboardInterrupt:
        parser.exit(130, '\nInterrupted. Partial download retained; run the same command to resume.\n')
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
