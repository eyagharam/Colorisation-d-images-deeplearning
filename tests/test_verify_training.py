import hashlib
import json

import pytest
import torch

from src.ops.verify_training import verify


def test_changed_manifest_prevents_publication(tmp_path):
    manifest = tmp_path / 'train.csv'; manifest.write_text('original')
    metrics = {'mae_ab': 0.06}
    last, best = tmp_path / 'last.pt', tmp_path / 'best.pt'
    torch.save({'run_id': 'run', 'best_epoch': 4, 'manifests': {
        str(manifest): hashlib.sha256(manifest.read_bytes()).hexdigest()}}, last)
    torch.save({'epoch': 4, 'validation': metrics}, best)
    report = tmp_path / 'report.json'
    report.write_text(json.dumps({'run_id': 'run', 'best_epoch': 4, 'last_checkpoint': str(last),
                                  'checkpoint': str(best), 'validation': metrics}))
    verify(report)
    manifest.write_text('changed')
    with pytest.raises(ValueError, match='Manifest changed'):
        verify(report)
