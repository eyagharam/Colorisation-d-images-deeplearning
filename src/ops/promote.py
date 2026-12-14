"""Promote a registered candidate to the ``champion`` alias, with a recorded decision.

``register.py`` only ever publishes ``candidate`` versions. Promotion is a separate,
explicit step: the candidate must carry the gating metric, must not be worse than the
current champion (and an optional baseline model), and every decision is logged as an
MLflow run in the ``colorization_promotions`` experiment.
"""
import argparse
import json
from datetime import datetime, timezone
from src.ops.console import utf8_console

DEFAULT_METRIC = 'validation_full/mae_ab'
CHAMPION = 'champion'


def _metric(client, model_version, metric):
    value = client.get_run(model_version.run_id).data.metrics.get(metric)
    if value is None:
        raise ValueError(f'{model_version.name} v{model_version.version} has no metric {metric!r}')
    return float(value)


def _by_alias(client, name, alias):
    from mlflow.exceptions import MlflowException
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def promote(name, version, *, reason, tracking_uri='sqlite:///mlflow.db',
            metric=DEFAULT_METRIC, baseline=None):
    """Move ``champion`` to ``name`` version ``version`` if the gate passes (lower metric is better).

    ``baseline`` is an optional ``other-name@alias`` that the candidate must also beat,
    e.g. ``coco-colorizer-unet@candidate`` when promoting the ResNet18 model.
    """
    if not reason or not reason.strip():
        raise ValueError('A promotion needs a written reason (who decided, on which evidence)')
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    # A version number ("3") or an alias ("candidate").
    candidate = (client.get_model_version(name, str(version)) if str(version).isdigit()
                 else client.get_model_version_by_alias(name, str(version)))
    if candidate.tags.get('role') not in {'candidate', CHAMPION}:
        raise ValueError('Only versions published by register.py (role=candidate) can be promoted')
    value = _metric(client, candidate, metric)

    current = _by_alias(client, name, CHAMPION)
    if current is not None and str(current.version) == str(candidate.version):
        if current.tags.get('deployment_approved') == 'true':
            return {'registered_name': name, 'version': str(candidate.version), 'alias': CHAMPION,
                    'promoted': False, 'detail': 'already champion'}
        current = None  # alias set by hand, without a recorded decision: record one now
    checks = {}
    if current is not None:
        checks[f'{name}@{CHAMPION}'] = _metric(client, current, metric)
    if baseline:
        base_name, _, base_alias = baseline.partition('@')
        base = _by_alias(client, base_name, base_alias or CHAMPION)
        if base is None:
            raise ValueError(f'Baseline {baseline} does not exist in the registry')
        checks[baseline] = _metric(client, base, metric)
    worse = {ref: ref_value for ref, ref_value in checks.items() if value > ref_value}
    if worse:
        raise ValueError(f'Candidate {metric}={value:.6f} is worse than {worse}; promotion refused')

    decided_at = datetime.now(timezone.utc).isoformat()
    decision = {'registered_name': name, 'version': str(candidate.version), 'metric': metric,
                'candidate_value': value, 'compared_with': checks,
                'previous_champion': str(current.version) if current is not None else None,
                'reason': reason.strip(), 'decided_at_utc': decided_at}
    mlflow.set_experiment('colorization_promotions')
    with mlflow.start_run(run_name=f'promote-{name}-v{candidate.version}') as run:
        mlflow.set_tags({'registered_name': name, 'promoted_version': str(candidate.version),
                         'previous_champion': decision['previous_champion'] or 'none'})
        mlflow.log_params({'gating_metric': metric, 'baseline': baseline or 'none'})
        mlflow.log_metric('candidate/' + metric, value)
        for ref, ref_value in checks.items():
            mlflow.log_metric('reference/' + ref.replace('@', '_at_') + '/' + metric, ref_value)
        mlflow.log_dict(decision, 'decision.json')
    client.set_registered_model_alias(name, CHAMPION, candidate.version)
    client.set_model_version_tag(name, candidate.version, 'role', CHAMPION)
    client.set_model_version_tag(name, candidate.version, 'deployment_approved', 'true')
    client.set_model_version_tag(name, candidate.version, 'promotion_run_id', run.info.run_id)
    client.set_model_version_tag(name, candidate.version, 'promoted_at_utc', decided_at)
    if current is not None:
        client.set_model_version_tag(name, current.version, 'role', 'retired_champion')
    return {**decision, 'alias': CHAMPION, 'promoted': True, 'promotion_run_id': run.info.run_id}


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='Registered model name')
    parser.add_argument('--version', required=True,
                        help='Registered model version to promote, or an alias such as candidate')
    parser.add_argument('--reason', required=True, help='Why this version is promoted')
    parser.add_argument('--metric', default=DEFAULT_METRIC)
    parser.add_argument('--baseline', help='Other model to beat, as name@alias')
    parser.add_argument('--tracking-uri', default='sqlite:///mlflow.db')
    args = parser.parse_args()
    print(json.dumps(promote(args.name, args.version, reason=args.reason,
                             tracking_uri=args.tracking_uri, metric=args.metric,
                             baseline=args.baseline), indent=2))


if __name__ == '__main__':
    main()
