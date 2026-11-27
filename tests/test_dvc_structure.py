from pathlib import Path
import yaml


def test_dvc_stages_exist():
    dvc=yaml.safe_load(Path('dvc.yaml').read_text(encoding='utf-8'))
    assert {'audit_train','audit_test','split','train_unet','train_pix2pix'}.issubset(dvc['stages'])
    assert 'configs/unet_coco128_full.yaml' in dvc['stages']['train_unet']['cmd']
    # Repro must not silently retrain or replace the reviewed split manifests.
    assert all(stage.get('frozen') for stage in dvc['stages'].values())
    # Models have dedicated .dvc pointers; duplicate ownership in a stage is invalid.
    assert not dvc['stages']['train_unet'].get('outs')
    assert not dvc['stages']['train_pix2pix'].get('outs')
