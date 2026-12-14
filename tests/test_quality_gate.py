import json

import yaml

from src.ops.quality_gate import check


def test_documented_selected_model_passes_the_gate():
    report = check('configs/quality_gate.yaml')
    assert report['selected'] == 'resnet18'
    assert report['failures'] == []
    assert len(report['passed']) == 4


def test_regression_or_baseline_win_fails_the_gate(tmp_path):
    results = json.loads(open('docs/evidence/resultats_finaux_20261127.json',
                              encoding='utf-8-sig').read())
    results['test']['resnet18']['metrics']['lpips'] = 0.2        # above the limit
    results['test']['resnet18']['metrics']['mae_ab'] = 0.0695    # under limit, worse than U-Net
    results['validation']['resnet18']['n_images'] = 512          # too few images
    path = tmp_path / 'results.json'
    path.write_text(json.dumps(results), encoding='utf-8')
    config = yaml.safe_load(open('configs/quality_gate.yaml', encoding='utf-8'))
    config['results'] = str(path)
    config_path = tmp_path / 'gate.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')

    failures = '\n'.join(check(config_path)['failures'])
    assert 'test/lpips' in failures and 'above limit' in failures
    assert 'test/mae_ab' in failures and 'not better than unet' in failures
    assert 'validation: only 512 images' in failures
