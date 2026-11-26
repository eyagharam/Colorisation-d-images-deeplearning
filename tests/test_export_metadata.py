import hashlib
import io
import json

import pytest

from src.models.export_onnx import export, read_validation_report


def make_evidence(tmp_path):
    checkpoint = tmp_path / 'best.pt'
    checkpoint.write_bytes(b'trusted-test-placeholder')
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    evidence = {'checkpoint': str(checkpoint), 'split': 'validation', 'n_images': 11829,
                'metrics': {'psnr': 23.64, 'ssim': 0.917, 'delta_e00': 9.81, 'mae_ab': 0.069}}
    path = tmp_path / 'validation.json'
    path.write_text(json.dumps(evidence), encoding='utf-8')
    return path, checkpoint, checksum, evidence


def test_validation_metadata_accepts_matching_legacy_and_hashed_reports(tmp_path):
    path, checkpoint, checksum, evidence = make_evidence(tmp_path)
    assert read_validation_report(path, checkpoint, checksum) == evidence
    evidence['checkpoint_sha256'] = checksum
    path.write_text(json.dumps(evidence), encoding='utf-8')
    assert read_validation_report(path, checkpoint, checksum)['n_images'] == 11829


@pytest.mark.parametrize('change', [
    {'split': 'test'}, {'checkpoint': 'different.pt'}, {'n_images': 0},
    {'n_images': True}, {'checkpoint_sha256': 'stale'},
    {'metrics': {'psnr': float('nan')}},
])
def test_validation_metadata_rejects_wrong_evidence(tmp_path, change):
    path, checkpoint, checksum, evidence = make_evidence(tmp_path)
    evidence.update(change)
    path.write_text(json.dumps(evidence), encoding='utf-8')
    with pytest.raises(ValueError):
        read_validation_report(path, checkpoint, checksum)


@pytest.mark.parametrize('existing', ['colorizer.onnx', 'colorizer.onnx.data', 'metadata.json'])
def test_export_preserves_existing_artifacts_before_loading_models(tmp_path, existing):
    target = tmp_path / existing
    target.write_bytes(b'user-artifact')
    with pytest.raises(FileExistsError):
        export(checkpoint='unused.pt', output=tmp_path / 'colorizer.onnx')
    assert target.read_bytes() == b'user-artifact'


def test_export_parity_metadata_and_backend_loading(tmp_path, monkeypatch):
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    import torch
    from PIL import Image
    from backend.app.inference import ONNXColorizer
    from src.models.architecture import UNetGenerator

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = tmp_path / 'generator.pt'
        model = UNetGenerator(base_channels=2).eval()
        torch.save({'generator': model.state_dict(), 'model': 'unet', 'base_channels': 2,
                    'image_size': 64, 'epoch': 7, 'validation': {'mae_ab': 0.1}}, checkpoint)
        evidence = {'checkpoint': str(checkpoint), 'split': 'validation', 'n_images': 11829,
                    'metrics': {'psnr': 23.64, 'ssim': 0.917, 'delta_e00': 9.81, 'mae_ab': 0.069}}
        evidence['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        report_path = tmp_path / 'validation.json'
        report_path.write_text(json.dumps(evidence), encoding='utf-8')
        output = tmp_path / 'isolated' / 'colorizer.onnx'
        result = export(checkpoint, output, validation_report=report_path)
        assert result['validation_n_images'] == 11829
        assert result['validation_checkpoint_match'] == 'sha256'
        assert result['validation'] == evidence['metrics']
        assert result['selection_validation'] == {'mae_ab': 0.1}
        assert result['checkpoint_epoch'] == 7
        assert len(result['parity_probes']) == 5
        assert result['max_abs_error'] < result['tolerance']
        for artifact in result['artifacts']:
            path = output.parent / artifact['name']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact['sha256']
        metadata = json.loads((output.parent / 'metadata.json').read_text(encoding='utf-8'))
        assert metadata == result

        monkeypatch.setenv('MONITOR_LOG', str(tmp_path / 'events.jsonl'))
        monkeypatch.setenv('REFERENCE_STATS_PATH', str(tmp_path / 'no_reference.json'))
        colorizer = ONNXColorizer(output)
        assert colorizer.model_version == result['model_version']
        assert 'coco64-epoch7' in colorizer.model_version
        image = io.BytesIO()
        Image.new('L', (64, 64), 128).save(image, format='PNG')
        png, latency = colorizer.predict_bytes(image.getvalue())
        with Image.open(io.BytesIO(png)) as decoded:
            assert decoded.size == (64, 64)
            assert decoded.mode == 'RGB'
        assert latency >= 0
    finally:
        torch.set_num_threads(threads)
