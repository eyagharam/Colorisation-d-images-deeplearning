from pathlib import Path
import yaml


def test_dvc_stages_exist():
    dvc=yaml.safe_load(Path('dvc.yaml').read_text(encoding='utf-8'))
    assert {'audit_train','audit_test','split','train_unet','train_pix2pix'}.issubset(dvc['stages'])
    assert 'reports/metrics/unet_validation.json' in str(dvc['stages']['train_unet'])
