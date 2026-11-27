"""Build a factual LaTeX report from saved evidence, without training or invented scores."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
import sqlite3
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def escape(value):
    mapping = {'\\': r'\textbackslash{}', '_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#',
               '{': r'\{', '}': r'\}', '$': r'\$', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(mapping.get(char, char) for char in str(value))


def build(output, compile_pdf=True):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {'generated_at_paris': datetime.now(ZoneInfo('Europe/Paris')).isoformat()}
    sections = ['Compilation des preuves : ' + escape(snapshot['generated_at_paris']) + '.']
    table = [r'\begin{tabular}{lrrrrr}', r'\hline Modèle & PSNR & SSIM & DeltaE00 & MAE ab & LPIPS \\ \hline']
    choices = [('reports/audit/reviewed_evaluation_20261127/comparison512/summary.json', 'ResNet18 full', 'Validation filtrée'),
               ('reports/audit/resnet18_full_validation512/summary.json', 'ResNet18 full', 'Validation historique avant filtrage'),
               ('reports/audit/resnet18_neutral_pilot_validation512/summary.json', 'ResNet18 pilote', 'Validation historique avant filtrage')]
    relative, candidate_label, comparison_scope = next((item for item in choices if (ROOT / item[0]).is_file()), choices[-1])
    path = ROOT / relative
    if path.is_file():
        comparison = json.loads(path.read_text(encoding='utf-8'))
        snapshot['validation512'] = comparison
        snapshot['validation512_source'] = relative
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels = ['Gris', 'U-Net full', 'Pix2Pix full', candidate_label]
        keys = ['gray', 'unet', 'pix2pix', 'candidate']
        figure, axes = plt.subplots(1, 3, figsize=(9, 3.4))
        for ax, metric, title in zip(axes, ['mae_ab', 'lpips_squeeze_v0_1', 'chroma_ratio'],
                                     ['MAE ab (plus bas)', 'LPIPS (plus bas)', 'Chroma / référence']):
            ax.bar(labels, [comparison['summary'][k][metric] for k in keys],
                   color=['#999999', '#5276a7', '#b87843', '#3c9472'])
            ax.set_title(title, fontsize=10); ax.tick_params(axis='x', labelrotation=30, labelsize=8)
            ax.grid(axis='y', alpha=0.2); ax.set_axisbelow(True)
        figure.tight_layout(); figure.savefig(output / 'quality.png', dpi=160); plt.close(figure)
        pilot = ROOT / 'reports/metrics/unet_resnet18_coco128_full.json'
        curve_label = 'full'
        if not pilot.exists():
            pilot = ROOT / 'reports/metrics/unet_resnet18_neutral_frozen_pilot.json'
            curve_label = 'pilote'
        if pilot.exists() and (ROOT / 'mlflow.db').exists():
            run_id = json.loads(pilot.read_text(encoding='utf-8'))['run_id']
            with sqlite3.connect(f'file:{(ROOT / "mlflow.db").as_posix()}?mode=ro', uri=True) as db:
                rows = db.execute('SELECT key,step,value FROM metrics WHERE run_uuid=? AND key IN (?,?) ORDER BY step',
                                   (run_id, 'train/generator_loss', 'validation/mae_ab')).fetchall()
            figure, ax = plt.subplots(figsize=(7, 3))
            for key, label in [('train/generator_loss', 'L1 apprentissage'), ('validation/mae_ab', 'MAE validation')]:
                selected = [(r[1], r[2]) for r in rows if r[0] == key]
                if selected:
                    ax.plot(*zip(*selected), marker='o', label=label)
            ax.set_xlabel(f'Époque ResNet18 ({curve_label})'); ax.set_ylabel('Erreur ab normalisée')
            ax.legend(); ax.grid(alpha=0.2); figure.tight_layout()
            figure.savefig(output / 'pilot_learning.png', dpi=160); plt.close(figure)
        for key, label in [('gray', 'Gris'), ('unet', 'U-Net full'), ('pix2pix', 'Pix2Pix full'), ('candidate', candidate_label)]:
            row = comparison['summary'][key]
            values = [row[k] for k in ('psnr', 'ssim', 'delta_e00', 'mae_ab', 'lpips_squeeze_v0_1')]
            table.append(label + ' & ' + ' & '.join(f'{v:.4f}' for v in values) + r' \\')
        table += [r'\hline\end{tabular}', '\n',
                  comparison_scope + '. Échantillon interne fixe : 512 images, seed 42, 128 fois 128 pixels. LPIPS-SqueezeNet v0.1. '
                  'Les budgets des modèles diffèrent ; il ne s’agit pas d’une ablation isolant chaque facteur.']
    else:
        table = ['Comparaison de validation non disponible.']
    sections.append('\\subsection{Comparaison sauvegardée sur 512 images}\n' + '\n'.join(table))
    for title, relative, control, labels in [
        ('Ablation du préentraînement', 'resnet18_pretrained_vs_random512', 'unet', ['Aléatoire gelé', 'ImageNet gelé']),
        ('Ablation de normalisation spectrale', 'pix2pix_spectral_vs_control512', 'pix2pix', ['Sans SN', 'Avec SN'])]:
        path = ROOT / 'reports/audit' / relative / 'summary.json'
        if not path.exists():
            continue
        ablation = json.loads(path.read_text(encoding='utf-8'))
        snapshot[relative] = ablation
        sections.append('\\subsection{' + title + '}')
        rows = [r'\begin{tabular}{lrrrrr}\hline Variante & PSNR & SSIM & DeltaE00 & MAE ab & LPIPS \\ \hline']
        for key, label in zip([control, 'candidate'], labels):
            metrics = ablation['summary'][key]
            rows.append(label + ' & ' + ' & '.join(f'{metrics[k]:.4f}' for k in
                       ('psnr', 'ssim', 'delta_e00', 'mae_ab', 'lpips_squeeze_v0_1')) + r' \\')
        rows.append(r'\hline\end{tabular}')
        sections.append('\n'.join(rows))
        sections.append('Pilotes appariés sur 8 192 images par phase, seed 42, mêmes 512 références historiques. '
                        'Évaluation avant filtrage du contenu, distincte du test filtré ; une seule seed. '
                        'Le warm-start GAN hérite des poids U-Net full et de leur exposition aux données.')
    fid_source = 'reports/audit/resnet18_full_fid2048/summary.json'
    if (ROOT / 'reports/audit/reviewed_evaluation_20261127/fid2048/summary.json').exists():
        fid_source = 'reports/audit/reviewed_evaluation_20261127/fid2048/summary.json'
    docker_source = 'reports/audit/docker_release.json'
    if (ROOT / 'reports/audit/delivery_20261127/docker.json').exists():
        docker_source = 'reports/audit/delivery_20261127/docker.json'
    for name, relative in [('U-Net full historique', 'reports/metrics/unet_coco128_full.json'),
                           ('Pix2Pix full historique', 'reports/metrics/pix2pix_coco128_full.json'),
                           ('Entraînement ResNet18 complet', 'reports/metrics/unet_resnet18_coco128_full.json'),
                           ('Continuation séquentielle', 'reports/audit/full_resnet18_20261126/continuation/status.json'),
                           ('Ablation encodeur aléatoire', 'reports/metrics/unet_resnet18_random_neutral_frozen_pilot.json'),
                           ('Ablation GAN spectrale', 'reports/metrics/pix2pix_warmstart_spectral_pilot.json'),
                           ('Extension CVAE', 'models/checkpoints/latent_resnet18_pilot.json'),
                           ('FID validation', fid_source),
                           ('Benchmark du service actuel', 'reports/metrics/unet_current_service_benchmark_20261126.json'),
                           ('Benchmark du candidat ResNet18', 'reports/metrics/resnet18_full_service_benchmark.json'),
                           ('Recette Docker', docker_source),
                           ('Finalisation de livraison', 'reports/audit/delivery_20261127/status.json'),
                           ('Audit des doublons', 'reports/audit/duplicates_complete/summary.json')]:
        file = ROOT / relative
        sections.append('\\subsection{' + escape(name) + '}')
        if not file.exists():
            sections.append('Résultat non encore disponible au moment de cette compilation. Aucun score supposé.')
            continue
        data = json.loads(file.read_text(encoding='utf-8'))
        snapshot[name] = data
        if 'validation' in data:
            labels = {'psnr': 'PSNR', 'ssim': 'SSIM', 'delta_e00': 'DeltaE00', 'mae_ab': 'MAE ab',
                      'prior_zero_mae_ab': 'MAE ab, latent nul',
                      'prior_sample_mean_abs_ab_difference': 'Variation ab moyenne',
                      'train_elbo_l1_beta_kl': 'L1 + beta KL train'}
            values = ', '.join(f'{labels.get(k, k)} = {v:.4f}' for k, v in data['validation'].items())
            text = f"Run : {data['run_id']}. Meilleure époque : {data.get('best_epoch', data.get('epoch'))}. Images train : {data.get('n_train', 'non renseigné')}. " + values
        elif 'fid' in data:
            values = ', '.join(f'{k} = {v:.3f}' for k, v in data['fid'].items())
            inception = ', '.join(f'{k} = {v["mean"]:.3f} (écart-type {v["std"]:.3f})'
                                  for k, v in data.get('inception_score', {}).items())
            scope = 'filtrée' if 'reviewed_evaluation' in relative else 'historique avant filtrage'
            text = (f"Validation {scope}, {data['n_images']} images. FID : {values}. IS : {inception}. "
                    'Inception compatible torch-fidelity, 2048 caractéristiques ; IS sur dix groupes. '
                    'FID biaisé à petit effectif ; comparaison limitée au même protocole. '
                    'IS ne mesure pas la justesse des couleurs conditionnelles.')
        elif 'onnx_only' in data:
            network, total = data['onnx_only'], data['decode_to_png']
            text = (f"CPU, entrée {data['input_size'][0]} par {data['input_size'][1]} pixels. "
                    f"Réseau seul : médiane {network['p50_ms']:.2f} ms, p95 {network['p95_ms']:.2f} ms. "
                    f"Décodage à PNG : médiane {total['p50_ms']:.2f} ms, p95 {total['p95_ms']:.2f} ms. "
                    f"RSS observé : {data['observed_process_rss_peak_mb']:.1f} Mio. "
                    'Image procédurale et vingt répétitions ; pas de mesure HTTP ni navigateur. '
                    'Conditions de charge variables ; RSS observé entre appels, pas maximum allocateur.')
        elif 'cross_split_exact' in data:
            text = f"Groupes exacts entre splits : { {k: len(v) for k,v in data['cross_split_exact'].items()} }. " + data['limitations']
        else:
            text = f"Phase/statut : {data.get('phase', data.get('status'))}. Étapes terminées : {len(data.get('completed', []))}. " + str(data.get('error', data.get('reason', '')))
        sections.append(escape(text))
    sections.append(r'\subsection{Test final réservé}')
    any_test = False
    for name in ('unet', 'pix2pix', 'resnet18'):
        path = ROOT / f'reports/metrics/final_test_{name}.json'
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8')); snapshot['test_' + name] = data
            sections.append(escape(f"{name}, {data['n_images']} images : {data['metrics']}")); any_test = True
    if not any_test:
        sections.append('Le benchmark brut de 5 000 images n’est pas exécuté. La sélection est fixée sur validation avant l’accès aux scores du test. '
                        'Un doublon exact inter-partitions bloque automatiquement le test et exige une revue.')
    reviewed_manifest = ROOT / 'data/processed/manifests_reviewed_20261127/summary.json'
    if reviewed_manifest.exists():
        protocol = json.loads(reviewed_manifest.read_text(encoding='utf-8'))
        snapshot['reviewed_protocol'] = protocol
        sections.append(r'\subsection{Évaluation après revue de contenu}')
        sections.append('Après inspection des dix paires : un doublon exact, huit paires de même scène, '
                        'un faux positif. Six références de validation et trois références de test sont '
                        'exclues des nouvelles listes seulement. Les images et le train restent inchangés. '
                        'Le test filtré comporte 4 997 images, la validation 11 823. Les scores historiques '
                        'ne sont pas remplacés. La sélection initiale des checkpoints utilisait la validation originale.')
        for split in ('validation', 'test'):
            sections.append(r'\paragraph{' + ('Validation filtrée' if split == 'validation' else 'Test filtré') + '}')
            table = [r'\begin{tabular}{lrrrrrr}\hline Modèle & N & PSNR & SSIM & DeltaE00 & MAE & LPIPS \\ \hline']
            available = False
            for name in ('unet', 'pix2pix', 'resnet18'):
                file = ROOT / f'reports/audit/reviewed_evaluation_20261127/{split}_{name}.json'
                if file.exists():
                    data = json.loads(file.read_text(encoding='utf-8')); snapshot[f'reviewed_{split}_{name}'] = data
                    scores = data['metrics']; available = True
                    values = [str(data['n_images'])] + [f'{scores[k]:.4f}' for k in ('psnr', 'ssim', 'delta_e00', 'mae_ab')]
                    values.append(f'{scores["lpips"]:.4f}' if 'lpips' in scores else '--')
                    table.append(name + ' & ' + ' & '.join(values) + r' \\')
            table.append(r'\hline\end{tabular}')
            sections.append('\n'.join(table) if available else 'Calcul non encore terminé ; aucune valeur supposée.')
    selection_file = ROOT / 'reports/audit/reviewed_evaluation_20261127/selection_before_test.json'
    export_metadata = ROOT / 'models/export/reviewed_selected_20261127/metadata.json'
    if selection_file.exists() and export_metadata.exists():
        selection = json.loads(selection_file.read_text(encoding='utf-8'))
        exported = json.loads(export_metadata.read_text(encoding='utf-8'))
        if selection['checkpoint_sha256'] != exported['checkpoint_sha256']:
            raise ValueError('Reviewed export differs from the checkpoint selected before test')
        snapshot['selection_before_test'] = selection
        snapshot['reviewed_export'] = exported
        sections.append(r'\subsection{Sélection figée et export filtré}')
        sections.append(escape(
            f"Modèle choisi avant lecture des tests : {selection['selected']}. "
            'Règle : améliorer simultanément la MAE sur toute la validation filtrée et le LPIPS commun sur 512 images. '
            f"Export associé à {exported['validation_n_images']} images de validation, "
            f"rapport lié au checkpoint par {exported['validation_checkpoint_match']}. "
            f"Erreur absolue maximale ONNX/PyTorch sur cinq sondes : {exported['max_abs_error']:.2e}. "
            'Compose est configuré pour cet export par défaut ; '
            'sa version chargée est documentée dans la recette Docker lorsqu’elle est disponible.'))
    recipe_path = ROOT / 'docs/evidence/recette_locale_20261127.json'
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
        snapshot['local_browser_recipe'] = recipe
        passed = sum(value == 'passed' for value in recipe['checks'].values())
        sections.append(r'\subsection{Recette HTTP et navigateur réelle}')
        sections.append(escape(
            f"Statut : {recipe['status']}, {passed} contrôles réussis, {recipe['finished_utc']}. "
            f"Modèle chargé : {recipe['health']['model_version']}. "
            'Quatre endpoints, erreurs d’upload, sélection de démonstration et fichier local, '
            'comparateur, sortie PNG, variantes apprises et latences client/serveur vérifiés. '
            'Chrome installé en mode headless, React de production et véritable ONNX local ; '
            'ce contrôle ne valide ni le runtime Docker, ni une webcam physique, ni l’acceptation visuelle humaine.'))
    docker_browser_path = ROOT / 'docs/evidence/recette_docker_navigateur_20261127.json'
    docker_images_path = ROOT / 'docs/evidence/docker_images_20261127.json'
    if docker_browser_path.exists() and docker_images_path.exists():
        browser = json.loads(docker_browser_path.read_text(encoding='utf-8'))
        images = json.loads(docker_images_path.read_text(encoding='utf-8'))
        snapshot['docker_browser_recipe'] = browser
        snapshot['docker_image_recipe'] = images
        passed = sum(value == 'passed' for value in browser['checks'].values())
        sections.append(r'\subsection{Recette Docker complète}')
        sections.append(escape(
            f"Navigateur : {browser['status']}, {passed} contrôles, {browser['finished_utc']}. "
            f"Version servie : {browser['health']['model_version']}, variantes disponibles : "
            f"{browser['health']['latent_available']}. "
            'Les images backend, frontend nginx et MLflow sont construites ; leurs identifiants sont conservés. '
            f"Test isolé de l’image MLflow : {images['status']} (santé, création d’expérience, création/lecture Registry). "
            'La base de test a été créée dans un conteneur temporaire supprimé après contrôle ; '
            'elle ne remplace pas le tracking Windows. La webcam physique et l’acceptation visuelle humaine restent à vérifier.'))
        screenshot = ROOT / 'docs/evidence/recette_docker_application_20261127.png'
        if screenshot.exists():
            shutil.copy2(screenshot, output / 'docker_application.png')
            sections.append(r'\begin{figure}[htbp]\centering'
                            r'\includegraphics[width=0.85\linewidth,height=0.45\textheight,keepaspectratio]{docker_application.png}'
                            r'\caption{Recette réelle de React et FastAPI sous Docker, sur une fixture procédurale. '
                            r'Cette image vérifie le parcours logiciel, pas la qualité sur COCO.}\end{figure}')
    checks = ROOT / 'reports/audit/finalisation_checks/pytest_reviewed.xml'
    if not checks.exists():
        checks = ROOT / 'reports/audit/finalisation_checks/pytest.xml'
    if checks.exists():
        suites = list(ET.parse(checks).getroot().iter('testsuite'))
        total = sum(int(s.get('tests', 0)) for s in suites)
        failures = sum(int(s.get('failures', 0)) + int(s.get('errors', 0)) for s in suites)
        snapshot['software_checks'] = {'junit_source': str(checks.relative_to(ROOT)),
                                       'tests': total, 'failures_and_errors': failures}
        sections.append(f'\\subsection{{Tests automatisés}}\nJUnit local : {total} tests, {failures} échecs/erreurs.')
    (output / 'facts.tex').write_text('% Generated from evidence; do not edit.\n' + '\n\n'.join(sections), encoding='utf-8')
    (output / 'evidence.json').write_text(json.dumps(snapshot, indent=2), encoding='utf-8')
    # Keep small evidence portable in Git; datasets, models and bulk logs stay in DVC/ignored folders.
    if 'selection_before_test' in snapshot:
        portable = {'generated_at_paris': snapshot['generated_at_paris'],
                    'selection': snapshot['selection_before_test'],
                    'software_checks': snapshot.get('software_checks'),
                    'validation': {name: snapshot.get('reviewed_validation_' + name)
                                   for name in ('unet', 'pix2pix', 'resnet18')},
                    'test': {name: snapshot.get('reviewed_test_' + name)
                             for name in ('unet', 'pix2pix', 'resnet18')},
                    'fid_is': snapshot.get('FID validation'),
                    'docker': snapshot.get('Recette Docker'),
                    'delivery_status': snapshot.get('Finalisation de livraison'),
                    'local_browser_recipe': snapshot.get('local_browser_recipe'),
                    'docker_browser_recipe': snapshot.get('docker_browser_recipe'),
                    'docker_image_recipe': snapshot.get('docker_image_recipe')}
        destination = ROOT / 'docs/evidence/resultats_finaux_20261127.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(portable, ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.copy2(ROOT / 'report/main.tex', output / 'main.tex')
    if compile_pdf:
        compiler = ROOT / '.tools/tectonic/tectonic.exe'
        executable = str(compiler) if compiler.is_file() else shutil.which('tectonic')
        if not executable:
            raise FileNotFoundError('LaTeX source generated; install/use a portable Tectonic compiler to produce PDF')
        env = os.environ.copy()
        cache = ROOT / '.tools/tex-cache'
        cache.mkdir(parents=True, exist_ok=True)
        env.update(TECTONIC_CACHE_DIR=str(cache), XDG_CACHE_HOME=str(cache))
        if os.name == 'nt' and not env.get('FONTCONFIG_FILE'):
            config = ET.Element('fontconfig')
            ET.SubElement(config, 'dir').text = (Path(env.get('WINDIR', 'C:/Windows')) / 'Fonts').as_posix()
            ET.SubElement(config, 'cachedir').text = (cache / 'fontconfig').as_posix()
            font_config = cache / 'fonts.conf'
            ET.ElementTree(config).write(font_config, encoding='utf-8', xml_declaration=True)
            env['FONTCONFIG_FILE'] = str(font_config)
        subprocess.run([executable, '--keep-logs', 'main.tex'], cwd=output, env=env, check=True)
        # Only refresh our own generated root PDF; preserve a user-edited replacement.
        root_pdf = ROOT / 'rapport_technique.pdf'
        ownership = ROOT / 'report/generated_artifacts.json'
        previous = json.loads(ownership.read_text()) if ownership.exists() else {}
        untouched = (not root_pdf.exists() or previous.get('rapport_technique.pdf') ==
                     hashlib.sha256(root_pdf.read_bytes()).hexdigest())
        if untouched:
            shutil.copy2(output / 'main.pdf', root_pdf)
            ownership.write_text(json.dumps({'rapport_technique.pdf': hashlib.sha256(root_pdf.read_bytes()).hexdigest()}, indent=2))
        else:
            print('Root PDF edited by user: preserved; updated PDF remains in build directory')
    print(f'Report evidence and LaTeX saved to {output}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', default=str(ROOT / 'report/build'))
    p.add_argument('--no-compile', action='store_true')
    a = p.parse_args()
    build(a.output_dir, not a.no_compile)
