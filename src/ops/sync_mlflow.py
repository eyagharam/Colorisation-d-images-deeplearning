"""Copy a local MLflow history (runs + Model Registry) to a remote tracking server.

Used once to copy the experiments recorded in the local ``mlflow.db`` (whose artifact
URIs are absolute paths of the training machine) into the ``tracking/`` MLflow server of
docker-compose. That server stores artifacts as portable ``mlflow-artifacts:/`` URIs, so the
``tracking/`` folder can be versioned with DVC and reopened on any machine::

    docker compose --profile tracking up -d mlflow
    python -m src.ops.sync_mlflow --source sqlite:///mlflow.db --target http://127.0.0.1:5000

Also works with any authenticated remote server (MLFLOW_TRACKING_USERNAME/PASSWORD).

Idempotent: every copied run and model version carries ``sync.source_*`` tags, and a
rerun skips what is already present. Source data are only read, never modified.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path
from src.ops.console import utf8_console

PAGE = 500
SYNC_RUN = 'sync.source_run_id'
SYNC_VERSION = 'sync.source_version'
# System tags that the target server sets itself or that point to the source machine.
SKIPPED_TAG_PREFIXES = ('mlflow.log-model.history', 'mlflow.source.name', 'mlflow.user')


def _all(fetch):
    token = None
    while True:
        page = fetch(token)
        yield from page
        token = page.token
        if not token:
            return


def _chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _artifact_files(client, run_id, path=None):
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            yield from _artifact_files(client, run_id, item.path)
        else:
            yield item


def _copy_run(src, dst, run, experiment_id, max_artifact_bytes):
    from mlflow.entities import Metric, Param
    tags = {key: value for key, value in run.data.tags.items()
            if not key.startswith(SKIPPED_TAG_PREFIXES)}
    tags[SYNC_RUN] = run.info.run_id
    target = dst.create_run(experiment_id, start_time=run.info.start_time,
                            tags=tags, run_name=run.info.run_name)
    target_id = target.info.run_id
    params = [Param(key, value) for key, value in run.data.params.items()]
    for chunk in _chunks(params, 100):
        dst.log_batch(target_id, params=chunk)
    metrics = []
    for key in run.data.metrics:
        metrics += [Metric(m.key, m.value, m.timestamp, m.step)
                    for m in src.get_metric_history(run.info.run_id, key)]
    for chunk in _chunks(metrics, 1000):
        dst.log_batch(target_id, metrics=chunk)
    skipped = []
    with tempfile.TemporaryDirectory() as tmp:
        for item in _artifact_files(src, run.info.run_id):
            if item.file_size is not None and item.file_size > max_artifact_bytes:
                skipped.append(item.path)
                continue
            local = src.download_artifacts(run.info.run_id, item.path, tmp)
            parent = str(Path(item.path).parent).replace('\\', '/')
            dst.log_artifact(target_id, local, None if parent == '.' else parent)
    if skipped:
        dst.set_tag(target_id, 'sync.skipped_large_artifacts', json.dumps(skipped)[:5000])
    dst.set_terminated(target_id, run.info.status, run.info.end_time)
    return target_id


def _copy_model_version(src, dst, version, target_run_id):
    import mlflow
    from mlflow.artifacts import download_artifacts
    with tempfile.TemporaryDirectory() as tmp:
        # Resolve the model files through the SOURCE registry, not the active (target) one.
        location = src.get_model_version_download_uri(version.name, version.version)
        local = download_artifacts(artifact_uri=location, dst_path=tmp)
        artifact_path = f'registered_model/{version.name}/v{version.version}'
        dst.log_artifacts(target_run_id, local, artifact_path)
    tags = dict(version.tags, **{SYNC_VERSION: f'{version.name}/{version.version}'})
    created = mlflow.register_model(f'runs:/{target_run_id}/{artifact_path}', version.name,
                                    tags=tags)
    if version.description:
        dst.update_model_version(version.name, created.version, description=version.description)
    return str(created.version)


def sync(source, target, *, max_artifact_mb=500):
    import mlflow
    from mlflow.entities import ViewType
    from mlflow.exceptions import MlflowException

    src = mlflow.MlflowClient(tracking_uri=source)
    dst = mlflow.MlflowClient(tracking_uri=target)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(target)
    max_bytes = int(max_artifact_mb * 1024 * 1024)
    run_map, report = {}, {'runs_copied': 0, 'runs_skipped': 0,
                           'versions_copied': 0, 'versions_skipped': 0}
    try:
        for experiment in _all(lambda t: src.search_experiments(ViewType.ACTIVE_ONLY, PAGE,
                                                                page_token=t)):
            existing = dst.get_experiment_by_name(experiment.name)
            target_experiment = (existing.experiment_id if existing else
                                 dst.create_experiment(experiment.name, tags=experiment.tags))
            for run in _all(lambda t: src.search_runs([experiment.experiment_id],
                                                      run_view_type=ViewType.ACTIVE_ONLY,
                                                      max_results=PAGE, page_token=t)):
                found = dst.search_runs([target_experiment],
                                        f"tags.`{SYNC_RUN}` = '{run.info.run_id}'",
                                        run_view_type=ViewType.ALL, max_results=1)
                if found:
                    run_map[run.info.run_id] = found[0].info.run_id
                    report['runs_skipped'] += 1
                    continue
                run_map[run.info.run_id] = _copy_run(src, dst, run, target_experiment, max_bytes)
                report['runs_copied'] += 1

        for model in _all(lambda t: src.search_registered_models(max_results=PAGE, page_token=t)):
            try:
                dst.get_registered_model(model.name)
            except MlflowException:
                dst.create_registered_model(model.name, tags=model.tags,
                                            description=model.description)
            done = {v.tags.get(SYNC_VERSION): str(v.version)
                    for v in dst.search_model_versions(f"name = '{model.name}'")}
            version_map = {}
            versions = sorted(src.search_model_versions(f"name = '{model.name}'"),
                              key=lambda v: int(v.version))
            for version in versions:
                key = f'{model.name}/{version.version}'
                if key in done:
                    version_map[str(version.version)] = done[key]
                    report['versions_skipped'] += 1
                    continue
                if version.run_id not in run_map:
                    raise ValueError(f'{key}: its run {version.run_id} was not copied (deleted?)')
                version_map[str(version.version)] = _copy_model_version(
                    src, dst, version, run_map[version.run_id])
                report['versions_copied'] += 1
            for alias, source_version in (model.aliases or {}).items():
                dst.set_registered_model_alias(model.name, alias,
                                               version_map[str(source_version)])
    finally:
        mlflow.set_tracking_uri(previous)
    return report


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default='sqlite:///mlflow.db')
    parser.add_argument('--target', default=os.getenv('MLFLOW_REMOTE_URI'), required=False)
    parser.add_argument('--max-artifact-mb', type=float, default=500)
    args = parser.parse_args()
    if not args.target:
        parser.error('--target (or MLFLOW_REMOTE_URI) is required')
    print(json.dumps(sync(args.source, args.target, max_artifact_mb=args.max_artifact_mb),
                     indent=2))


if __name__ == '__main__':
    main()
