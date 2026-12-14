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


def test_training_stages_track_hyperparameters_and_metrics():
    dvc = yaml.safe_load(Path('dvc.yaml').read_text(encoding='utf-8'))
    for stage in ('train_unet', 'train_pix2pix', 'train_resnet18'):
        spec = dvc['stages'][stage]
        (config, keys), = spec['params'][0].items()
        assert config in spec['cmd']
        values = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
        # Every tracked hyperparameter really exists in the training configuration.
        assert {'seed', 'learning_rate', 'batch_size'} <= set(keys) <= set(values)
        assert spec['metrics']
    final = dvc['metrics'][0]
    assert Path(final).is_file()


def test_compact_scores_match_the_official_results():
    import json
    import math
    scores = json.loads(Path('docs/evidence/scores_finaux.json').read_text(encoding='utf-8'))
    full = json.loads(Path('docs/evidence/resultats_finaux_20261127.json')
                      .read_text(encoding='utf-8-sig'))
    for split in ('validation', 'test'):
        for model, metrics in full[split].items():
            assert scores[split][model].keys() == metrics['metrics'].keys()
            for name, value in metrics['metrics'].items():
                assert math.isclose(scores[split][model][name], value, abs_tol=1e-5)
    for model, value in full['fid_is']['fid'].items():
        key = 'resnet18' if model == 'candidate' else model
        assert math.isclose(scores['fid_2048'][key], value, abs_tol=1e-3)
