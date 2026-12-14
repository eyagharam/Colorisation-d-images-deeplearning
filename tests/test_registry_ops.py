"""Promotion, registry download and remote synchronisation on a temporary MLflow store."""
import json

import pytest

mlflow = pytest.importorskip('mlflow')
onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from src.ops.fetch_model import _without_credentials, fetch  # noqa: E402
from src.ops.promote import promote  # noqa: E402
from src.ops.sync_mlflow import sync  # noqa: E402

SIZE = 4


def tiny_onnx():
    from onnx import TensorProto, helper
    graph = helper.make_graph(
        [helper.make_node('Concat', ['L', 'L'], ['ab'], axis=1)], 'tiny-L-to-ab',
        [helper.make_tensor_value_info('L', TensorProto.FLOAT, [1, 1, SIZE, SIZE])],
        [helper.make_tensor_value_info('ab', TensorProto.FLOAT, [1, 2, SIZE, SIZE])])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=9)


def publish(uri, name, mae, tmp_path):
    """Mimic register.py: a candidate version whose run holds metrics and metadata.json."""
    import mlflow.onnx
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name('colorization_registry') is None:
        client.create_experiment('colorization_registry',
                                 artifact_location=(tmp_path / 'artifacts').as_uri())
    mlflow.set_experiment('colorization_registry')
    with mlflow.start_run() as run:
        mlflow.log_params({'architecture': name, 'image_size': SIZE})
        for step, value in enumerate([mae * 1.2, mae * 1.1, mae], start=1):
            mlflow.log_metric('validation/mae_ab', value, step=step)
        mlflow.log_metric('validation_full/mae_ab', mae)
        mlflow.log_dict({'image_size': SIZE, 'model_name': name, 'model_version': f'{name}-test',
                         'validation': {'mae_ab': mae}}, 'evidence/metadata.json')
        info = mlflow.onnx.log_model(tiny_onnx(), name='generator')
    version = mlflow.register_model(info.model_uri, name,
                                    tags={'role': 'candidate', 'production_ready': 'false'})
    client.set_registered_model_alias(name, 'candidate', version.version)
    return run.info.run_id, str(version.version)


@pytest.fixture
def store(tmp_path):
    previous = mlflow.get_tracking_uri()
    uri = 'sqlite:///' + (tmp_path / 'mlflow.db').as_posix()
    # Keep every artifact inside the test folder (the default would be ./mlruns).
    mlflow.MlflowClient(tracking_uri=uri).create_experiment(
        'colorization_promotions', artifact_location=(tmp_path / 'promotions').as_uri())
    yield uri
    mlflow.set_tracking_uri(previous)


def test_promotion_is_gated_recorded_and_idempotent(store, tmp_path):
    _, v1 = publish(store, 'colorizer', 0.070, tmp_path)
    _, v2 = publish(store, 'colorizer', 0.065, tmp_path)
    _, worse = publish(store, 'colorizer', 0.080, tmp_path)
    with pytest.raises(ValueError, match='reason'):
        promote('colorizer', v1, reason=' ', tracking_uri=store)

    mlflow.MlflowClient(tracking_uri=store).set_registered_model_alias('colorizer', 'candidate', v1)
    first = promote('colorizer', 'candidate', reason='first deployment', tracking_uri=store)
    assert first['promoted'] and first['previous_champion'] is None
    assert first['version'] == v1
    second = promote('colorizer', v2, reason='better validation MAE', tracking_uri=store)
    assert second['previous_champion'] == v1
    assert promote('colorizer', v2, reason='again', tracking_uri=store)['promoted'] is False
    with pytest.raises(ValueError, match='worse'):
        promote('colorizer', worse, reason='should fail', tracking_uri=store)

    client = mlflow.MlflowClient(tracking_uri=store)
    champion = client.get_model_version_by_alias('colorizer', 'champion')
    assert str(champion.version) == v2 and champion.tags['deployment_approved'] == 'true'
    assert client.get_model_version('colorizer', v1).tags['role'] == 'retired_champion'
    decision = json.loads(open(client.download_artifacts(
        champion.tags['promotion_run_id'], 'decision.json', str(tmp_path)),
        encoding='utf-8').read())
    assert decision['reason'] == 'better validation MAE'
    assert decision['compared_with'] == {'colorizer@champion': pytest.approx(0.070)}


def test_promotion_must_also_beat_an_explicit_baseline(store, tmp_path):
    publish(store, 'unet', 0.069, tmp_path)
    _, version = publish(store, 'resnet', 0.072, tmp_path)
    with pytest.raises(ValueError, match='unet@candidate'):
        promote('resnet', version, reason='x', tracking_uri=store, baseline='unet@candidate')


def test_fetch_builds_a_servable_export_only_for_an_approved_champion(store, tmp_path):
    _, version = publish(store, 'colorizer', 0.065, tmp_path)
    client = mlflow.MlflowClient(tracking_uri=store)
    client.set_registered_model_alias('colorizer', 'champion', version)
    with pytest.raises(ValueError, match='promotion'):
        fetch('colorizer', output=tmp_path / 'refused', tracking_uri=store)
    promote('colorizer', version, reason='approved', tracking_uri=store)

    out = tmp_path / 'export'
    result = fetch('colorizer', output=out, tracking_uri=store)
    meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
    assert meta['registry'] == {'name': 'colorizer', 'alias': 'champion', 'version': version,
                                'run_id': meta['registry']['run_id'], 'tracking_uri': store}
    assert result['model_version'].endswith(f'+registry-colorizer-v{version}')
    with pytest.raises(FileExistsError):
        fetch('colorizer', output=out, tracking_uri=store)

    # The FastAPI backend serves the downloaded folder as is.
    from backend.app.inference import ONNXColorizer
    model = ONNXColorizer(out / 'colorizer.onnx')
    assert model.size == SIZE and model.model_version == result['model_version']


def test_tokens_never_leave_the_tracking_uri():
    assert (_without_credentials('https://eya:secret@mlflow.example.org/eya/repo')
            == 'https://mlflow.example.org/eya/repo')
    assert _without_credentials('sqlite:///mlflow.db') == 'sqlite:///mlflow.db'


def test_sync_copies_runs_history_artifacts_and_registry_once(store, tmp_path):
    run_id, version = publish(store, 'colorizer', 0.065, tmp_path)
    promote('colorizer', version, reason='approved', tracking_uri=store)
    target = 'sqlite:///' + (tmp_path / 'remote.db').as_posix()
    remote = mlflow.MlflowClient(tracking_uri=target)
    for name in ('colorization_registry', 'colorization_promotions'):
        remote.create_experiment(name, artifact_location=(tmp_path / 'remote' / name).as_uri())
    first = sync(store, target)
    assert first['runs_copied'] == 2 and first['versions_copied'] == 1
    copied = remote.search_runs(
        [remote.get_experiment_by_name('colorization_registry').experiment_id],
        f"tags.`sync.source_run_id` = '{run_id}'")[0]
    history = remote.get_metric_history(copied.info.run_id, 'validation/mae_ab')
    assert [m.step for m in history] == [1, 2, 3]
    assert copied.info.status == 'FINISHED'
    assert 'evidence/metadata.json' in {a.path for a in remote.list_artifacts(copied.info.run_id,
                                                                              'evidence')}
    champion = remote.get_model_version_by_alias('colorizer', 'champion')
    assert champion.tags['deployment_approved'] == 'true'
    assert remote.get_model_version_by_alias('colorizer', 'candidate').version == champion.version

    second = sync(store, target)
    assert second == {'runs_copied': 0, 'runs_skipped': 2, 'versions_copied': 0,
                      'versions_skipped': 1}
    # The copied model is servable from the remote registry.
    fetched = fetch('colorizer', output=tmp_path / 'from_remote', tracking_uri=target)
    assert fetched['registered_version'] == str(champion.version)
