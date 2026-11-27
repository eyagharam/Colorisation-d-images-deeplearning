"""Check saved best/last identities and immutable train/validation manifests."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def verify(report):
    training = json.loads(Path(report).read_text(encoding='utf-8'))
    last = torch.load(training['last_checkpoint'], map_location='cpu', weights_only=True)
    best = torch.load(training['checkpoint'], map_location='cpu', weights_only=True)
    if (last['run_id'] != training['run_id'] or last['best_epoch'] != training['best_epoch'] or
            best['epoch'] != training['best_epoch'] or best['validation'] != training['validation']):
        raise ValueError('Report, best checkpoint and last checkpoint disagree')
    for path, expected in last['manifests'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Manifest changed since training: ' + path)
    print('Best/last/report identities and manifest checksums verified')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True)
    verify(p.parse_args().report)
