from PIL import Image

from src.data.audit import audit_folder


def test_audit_reports_corruption(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "ok.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"bad-jpeg")
    result = audit_folder(tmp_path)
    assert result["files_found"] == 2
    assert result["files_checked"] == 2
    assert result["valid_checked"] == 1
    assert len(result["invalid_checked"]) == 1
