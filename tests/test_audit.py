from PIL import Image, ImageFile
import pytest

from src.data.audit import audit_folder


def test_audit_reports_corruption(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "ok.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"bad-jpeg")
    result = audit_folder(tmp_path)
    assert result["files_found"] == 2
    assert result["files_checked"] == 2
    assert result["valid_checked"] == 1
    assert len(result["invalid_checked"]) == 1


def test_pixel_audit_catches_truncated_jpeg_and_preserves_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(ImageFile, 'LOAD_TRUNCATED_IMAGES', False)
    valid = tmp_path / 'valid.jpg'
    Image.new('RGB', (64, 64), (20, 80, 140)).save(valid)
    damaged = tmp_path / 'truncated.jpg'
    damaged.write_bytes(valid.read_bytes()[:-2])  # JPEG end marker is missing.
    before = {path.name: path.read_bytes() for path in (valid, damaged)}
    structural = audit_folder(tmp_path)
    decoded = audit_folder(tmp_path, decode_pixels=True, progress_every=1)
    assert structural['valid_checked'] == 2
    assert decoded['pixel_decoding'] is True
    assert decoded['valid_checked'] == 1
    assert decoded['invalid_count'] == 1
    assert decoded['invalid_checked'][0]['file'].endswith('truncated.jpg')
    assert decoded['formats'] == {'JPEG': 1}
    assert {path.name: path.read_bytes() for path in (valid, damaged)} == before


def test_pixel_audit_limit_and_invalid_progress(tmp_path):
    Image.new('RGB', (16, 16)).save(tmp_path / 'a.png')
    Image.new('RGB', (16, 16)).save(tmp_path / 'b.png')
    result = audit_folder(tmp_path, limit=1, decode_pixels=True)
    assert result['files_found'] == 2
    assert result['files_checked'] == result['valid_checked'] == 1
    with pytest.raises(ValueError, match='progress_every'):
        audit_folder(tmp_path, progress_every=-1)
