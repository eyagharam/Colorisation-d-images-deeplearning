"""Deployment quality gate: fail (exit code 1) if the selected model misses its targets.

Reads the versioned final results and ``configs/quality_gate.yaml``; runs in CI on every push.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml


def check(config_path='configs/quality_gate.yaml'):
    config = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    results = json.loads(Path(config['results']).read_text(encoding='utf-8-sig'))
    selected, baseline = results['selection']['selected'], config['baseline']
    failures, passed = [], []
    for split, limits in config['max'].items():
        model = results[split][selected]
        reference = results[split][baseline]
        n_images = model['n_images']
        if n_images < config['min_images'][split]:
            failures.append(f'{split}: only {n_images} images evaluated')
        for metric, limit in limits.items():
            value = model['metrics'].get(metric)
            if value is None:
                failures.append(f'{split}/{metric}: missing for {selected}')
                continue
            line = f'{split}/{metric} = {value:.5f} (max {limit}, {baseline} {reference["metrics"][metric]:.5f})'
            if value > limit:
                failures.append(line + ' -> above limit')
            elif value >= reference['metrics'][metric]:
                failures.append(line + f' -> not better than {baseline}')
            else:
                passed.append(line)
    if results['software_checks']['failures_and_errors']:
        failures.append('recorded automated tests contain failures')
    return {'selected': selected, 'baseline': baseline, 'passed': passed, 'failures': failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/quality_gate.yaml')
    report = check(parser.parse_args().config)
    print(json.dumps(report, indent=2))
    sys.exit(1 if report['failures'] else 0)


if __name__ == '__main__':
    main()
