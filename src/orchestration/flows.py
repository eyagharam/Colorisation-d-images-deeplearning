"""Orchestration Prefect de la chaîne MLOps (aucun entraînement n'est relancé).

Deux flows :

* ``pipeline_mlops`` : données (DVC) -> porte de qualité -> comparaison MLflow ->
  promotion du champion -> déploiement -> contrôle de l'API en production.
* ``surveillance_production`` : contrôle de l'API et des alertes Prometheus, planifié
  toutes les 2 minutes.

Une task en échec est relancée automatiquement (``retries``). Si elle échoue encore après
ses relances, un hook ``on_failure`` déclenche une alerte : journal
``reports/monitoring/orchestration_alerts.jsonl``, log ERROR dans Prefect et, si la variable
``ALERT_WEBHOOK_URL`` est définie, un message Discord / Slack.

    prefect server start                               # interface : http://127.0.0.1:4200
    python -m src.orchestration.flows run              # une exécution du pipeline
    python -m src.orchestration.flows serve            # déploiements (bouton Run, planification)
"""
import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

ROOT = Path(__file__).resolve().parents[2]
MLFLOW_URI = os.getenv('ORCH_MLFLOW_URI', 'http://127.0.0.1:5000')
API_URL = os.getenv('ORCH_API_URL', 'http://127.0.0.1:8000')
PROMETHEUS_URL = os.getenv('ORCH_PROMETHEUS_URL', 'http://127.0.0.1:9090')
ALERT_LOG = Path(os.getenv('ORCH_ALERT_LOG', ROOT / 'reports/monitoring/orchestration_alerts.jsonl'))
CHAMPION_EXPORT = ROOT / 'models/export/registry_champion'
SELECTED, BASELINE = 'coco-colorizer-resnet18', 'coco-colorizer-unet'
COMPARED_METRICS = ('validation_full/mae_ab', 'validation_full/delta_e00',
                    'validation_full/psnr', 'validation_full/ssim')


# --------------------------------------------------------------------------- alertes
def send_alert(title, details, level='critical'):
    """Trace l'alerte (fichier JSONL) et la pousse vers un webhook si configuré."""
    event = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'level': level,
             'title': title, 'details': str(details)[:2000]}
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')
    webhook = os.getenv('ALERT_WEBHOOK_URL')
    if webhook:
        text = f'[{level.upper()}] {title}\n{event["details"]}'
        # "content" pour Discord, "text" pour Slack.
        body = json.dumps({'content': text[:1900], 'text': text}).encode()
        request = urllib.request.Request(webhook, body, {'Content-Type': 'application/json'})
        try:
            urllib.request.urlopen(request, timeout=10)
        except OSError as error:  # une alerte ne doit jamais faire tomber le pipeline
            event['webhook_error'] = str(error)
    return event


def alert_on_task_failure(task, task_run, state):
    send_alert(f'Task « {task_run.name} » en échec après ses relances', state.message)


def alert_on_flow_failure(flow, flow_run, state):
    send_alert(f'Flow « {flow_run.name} » ({flow.name}) en échec', state.message)


# --------------------------------------------------------------------------- tasks
def _run(*args):
    result = subprocess.run([sys.executable, '-m', *args], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    return result.returncode, (result.stdout + result.stderr).strip()


@task(name='1-verifier-donnees-dvc', on_failure=[alert_on_task_failure])
def verifier_donnees():
    """Les modèles, manifestes et l'historique MLflow correspondent aux pointeurs DVC."""
    logger = get_run_logger()
    report = {}
    for target in (['-R', 'models', 'data/processed'], ['tracking.dvc']):
        code, output = _run('dvc', 'status', *target)
        report[' '.join(target)] = output.splitlines()[-1] if output else ''
        if code != 0 or 'up to date' not in output:
            raise RuntimeError(f'DVC: données absentes ou modifiées ({" ".join(target)}):\n{output}'
                               '\n-> lancer `dvc pull`')
    logger.info('Données conformes à DVC : %s', report)
    return report


@task(name='2-porte-de-qualite', on_failure=[alert_on_task_failure])
def porte_de_qualite():
    """Les scores finaux du modèle retenu respectent les seuils de configs/quality_gate.yaml."""
    from src.ops.quality_gate import check
    report = check(str(ROOT / 'configs/quality_gate.yaml'))
    for line in report['passed']:
        get_run_logger().info('OK  %s', line)
    if report['failures']:
        raise RuntimeError('Porte de qualité refusée : ' + '; '.join(report['failures']))
    return report


@task(name='3-comparer-modeles-mlflow', retries=2, retry_delay_seconds=5,
      on_failure=[alert_on_task_failure])
def comparer_modeles():
    """Compare dans le registre MLflow le candidat ResNet18 et la référence U-Net."""
    import mlflow
    client = mlflow.MlflowClient(MLFLOW_URI)
    rows = []
    for name in (SELECTED, BASELINE):
        version = client.get_model_version_by_alias(name, 'candidate')
        metrics = client.get_run(version.run_id).data.metrics
        rows.append({'modele': name, 'version': version.version,
                     **{m.split('/')[-1]: round(metrics[m], 5) for m in COMPARED_METRICS if m in metrics}})
    create_table_artifact(key='comparaison-modeles', table=rows,
                          description='Validation complète (11 000+ images), lu dans MLflow')
    better = rows[0]['mae_ab'] < rows[1]['mae_ab']
    get_run_logger().info('MAE ab : %s=%s, %s=%s -> %s', SELECTED, rows[0]['mae_ab'], BASELINE,
                          rows[1]['mae_ab'], 'ResNet18 meilleur' if better else 'U-Net meilleur')
    return rows


@task(name='4-promouvoir-champion', retries=2, retry_delay_seconds=5,
      on_failure=[alert_on_task_failure])
def promouvoir_champion():
    """Alias ``champion`` seulement si le candidat bat la référence (décision tracée dans MLflow)."""
    from src.ops.promote import promote
    decision = promote(SELECTED, 'candidate', tracking_uri=MLFLOW_URI,
                       baseline=f'{BASELINE}@candidate',
                       reason='Pipeline Prefect : meilleure MAE de validation que la référence U-Net')
    get_run_logger().info('Promotion : %s', decision)
    return decision


@task(name='5-deployer-modele', retries=2, retry_delay_seconds=5,
      on_failure=[alert_on_task_failure])
def deployer_modele():
    """Télécharge ``champion`` depuis le registre dans le dossier servi par l'API, si nécessaire."""
    import mlflow
    from src.ops.fetch_model import fetch
    champion = mlflow.MlflowClient(MLFLOW_URI).get_model_version_by_alias(SELECTED, 'champion')
    metadata = CHAMPION_EXPORT / 'metadata.json'
    if metadata.is_file():
        deployed = json.loads(metadata.read_text(encoding='utf-8')).get('registry', {})
        if str(deployed.get('version')) == str(champion.version):
            get_run_logger().info('Champion v%s déjà déployé, rien à faire', champion.version)
            return {'version': str(champion.version), 'changed': False}
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / 'export'
        fetch(SELECTED, output=staged, tracking_uri=MLFLOW_URI)
        shutil.rmtree(CHAMPION_EXPORT, ignore_errors=True)
        shutil.copytree(staged, CHAMPION_EXPORT)
    get_run_logger().warning('Nouveau champion v%s déployé : redémarrer le backend '
                             '(docker compose restart backend)', champion.version)
    return {'version': str(champion.version), 'changed': True}


def _gradient_png():
    from PIL import Image
    image = Image.linear_gradient('L').resize((128, 128))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


@task(name='6-controler-api-production', retries=3, retry_delay_seconds=5,
      on_failure=[alert_on_task_failure])
def controler_api():
    """L'API répond, sert le modèle du registre et colorise réellement une image test."""
    with urllib.request.urlopen(f'{API_URL}/health', timeout=10) as response:
        health = json.load(response)
    if not health.get('model_ready'):
        raise RuntimeError(f'API démarrée mais aucun modèle chargé : {health}')
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="test.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + _gradient_png() + f'\r\n--{boundary}--\r\n'.encode()
    request = urllib.request.Request(f'{API_URL}/predict', body,
                                     {'Content-Type': f'multipart/form-data; boundary={boundary}'})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        prediction = json.load(response)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    colorized = prediction['image_png_base64']
    base64.b64decode(colorized, validate=True)  # la sortie est bien une image
    create_markdown_artifact(key='controle-api', markdown=(
        f'**Modèle servi** : `{health["model_version"]}`  \n'
        f'**Latence de la colorisation test** : {latency_ms} ms'))
    get_run_logger().info('API OK, modèle %s, colorisation test en %s ms',
                          health['model_version'], latency_ms)
    return {'model_version': health['model_version'], 'latency_ms': latency_ms}


@task(name='7-alertes-prometheus', retries=2, retry_delay_seconds=5,
      on_failure=[alert_on_task_failure])
def alertes_prometheus():
    """Relaie les alertes Prometheus actives (API arrêtée, latence, erreurs, dérive)."""
    try:
        with urllib.request.urlopen(f'{PROMETHEUS_URL}/api/v1/alerts', timeout=10) as response:
            alerts = json.load(response)['data']['alerts']
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(f'Prometheus injoignable : {error}') from error
    firing = [a for a in alerts if a.get('state') == 'firing']
    for alert in firing:
        send_alert(f'Prometheus : {alert["labels"].get("alertname")}',
                   alert.get('annotations', {}).get('summary', alert['labels']), level='warning')
    get_run_logger().info('%d alerte(s) Prometheus active(s)', len(firing))
    return [a['labels'].get('alertname') for a in firing]


# --------------------------------------------------------------------------- flows
@flow(name='pipeline-mlops', on_failure=[alert_on_flow_failure], log_prints=True)
def pipeline_mlops():
    """Chaîne complète, de la vérification des données au contrôle de la production."""
    verifier_donnees()
    porte_de_qualite()
    comparer_modeles()
    promouvoir_champion()
    deploiement = deployer_modele()
    controle = controler_api()
    alertes = alertes_prometheus()
    return {'deploiement': deploiement, 'api': controle, 'alertes_actives': alertes}


@flow(name='surveillance-production', on_failure=[alert_on_flow_failure])
def surveillance_production():
    """Contrôle périodique de l'API et des alertes Prometheus."""
    return {'api': controler_api(), 'alertes_actives': alertes_prometheus()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run', 'surveillance', 'serve'])
    command = parser.parse_args().command
    if command == 'run':
        pipeline_mlops()
    elif command == 'surveillance':
        surveillance_production()
    else:
        from prefect import serve
        serve(pipeline_mlops.to_deployment(name='execution-manuelle'),
              surveillance_production.to_deployment(name='toutes-les-2-minutes', interval=120))


if __name__ == '__main__':
    main()
