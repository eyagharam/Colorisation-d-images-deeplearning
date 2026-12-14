# Colorisation d'images noir et blanc — U-Net, Pix2Pix & MLOps

**Projet de Deep Learning Avancé — année universitaire 2026–2027.**
Axe 2 : intelligence artificielle générative en imagerie, selon les deux PDF de cadrage.

**DÉMARRAGE :** lire [MODE_D_EMPLOI.md](MODE_D_EMPLOI.md) puis parcourir les notebooks
numérotés dans `notebooks/` depuis **VS Code**.

## Architecture logique

```text
COCO RGB → audit → manifests train/validation/test → Lab (L → ab)
                                               ├─ U-Net baseline (L1)
                                               └─ Pix2Pix U-Net + PatchGAN (GAN + L1)
                     DVC ← datasets et checkpoints   MLflow ← paramètres, métriques et runs
                     → comparaison scientifique (PSNR/SSIM/DeltaE/LPIPS/FID)
                     → générateur sélectionné → ONNX → FastAPI → React
                                                       ↕
                                               Docker Compose + GitHub CI
```

## Livrables

- 12 notebooks de parcours (00–11) et un notebook de diagnostic (12) dans VS Code.
- Modules PyTorch réutilisables (`src/`) et configuration YAML.
- Splits COCO reproductibles, DVC (`dvc.yaml`), MLflow Tracking / Registry.
- Mesures de qualité, export ONNX, backend FastAPI et frontend React.
- Tests unitaires, workflows GitHub Actions, Docker Compose, guide détaillé.

## Chaîne MLOps

Description complète : [docs/MLOPS.md](docs/MLOPS.md).

- **DVC** : manifestes, modèles et historique MLflow sur un stockage S3 partagé (Backblaze B2) (`dvc pull -R models data/processed`, `dvc pull tracking.dvc`) ;
  pipeline `dvc.yaml` avec suivi des hyperparamètres et `dvc metrics show`.
- **MLflow** : runs et registre ; cycle `candidate` → `champion` par `src/ops/promote.py`
  (décision tracée), déploiement par `src/ops/fetch_model.py`.
- **Orchestration (Prefect)** : flows `pipeline-mlops` et `surveillance-production`, relances
  automatiques et alertes en cas d'échec d'une task (`src/orchestration/flows.py`).
- **CI** : lint, tests, porte de qualité du modèle (`configs/quality_gate.yaml`), build frontend.
- **CD** : smoke test des images Docker puis publication sur GitHub Container Registry ;
  déploiement par `docker-compose.ghcr.yml`.
- **Monitoring** : `GET /metrics` (Prometheus), tableau de bord Grafana et alertes
  (`docker compose --profile monitoring up -d`).

Mise en ligne des fichiers présents uniquement sur le PC d'entraînement :
[docs/A_FAIRE_BINOME.md](docs/A_FAIRE_BINOME.md).

**Important :** pas d'images COCO ni de checkpoints préentraînés dans cette archive.
Les essais techniques ne constituent pas des résultats expérimentaux finals.

## Exécution rapide (après installation de l'environnement et extraction des images)

```powershell
python scripts/check_environment.py
python scripts/check_dataset.py
python -m pytest -q tests backend/tests
python -m src.data.splits
python -m src.models.train --config configs/unet.yaml --smoke --epochs 1 --train-limit 32 --validation-limit 8 --image-size 64 --base-channels 8 --batch-size 2
```

Consulter **MODE_D_EMPLOI.md** pour les instructions complètes, adaptées à Windows.

État de reprise : [exigences des deux PDF et écarts restants](docs/CONFORMITE_PDF.md),
[réparation API et démarrage du modèle COCO entraîné](docs/REPRISE_API_2026-11-26.md).
Le [rendu pleine image](docs/RENDU_IMAGE_ENTIERE.md) conserve maintenant le cadrage
et les dimensions des photos ; la désaturation du modèle reste à améliorer.
Le [candidat MLflow Registry](docs/MLFLOW_REGISTRY_CANDIDAT.md) est enregistré
sous `coco-colorizer-unet`, version 1, alias `candidate` (non promu en production).
La [comparaison qualitative et perceptuelle](docs/QUALITE_VALIDATION_ET_PROCHAINE_EXPERIENCE.md)
sur 64 images et l'essai Pix2Pix initialisé depuis l'U-Net sont documentés séparément.
Après le pilote sans gain, le [prototype ResNet18 à encodeur gelé](docs/EXPERIENCE_RESNET18_ENCODEUR_GELE.md)
a terminé son pilote, avec un gain confirmé sur 512 images internes.

## Finalisation en cours

Le [plan de finalisation autorisé](docs/FINALISATION_AUTOMATISEE.md) distingue
les résultats obtenus des tâches en attente. Le full ResNet18 CPU, les trois
tests filtrés, FID/IS filtrés et sauvegardes locales sont terminés. La recette
locale et la recette Docker ont réussi, y compris les onze contrôles navigateur
sur FastAPI/nginx et la recette isolée de l'image MLflow. La webcam physique
et l'acceptation visuelle restent à vérifier. **Ne pas relancer un entraînement**.
Consulter le [bilan des résultats filtrés](docs/RESULTATS_FILTRES_2026-11-27.md)
et la [trame de démonstration sans slides](docs/DEMONSTRATION_15_20_MIN.md).

```powershell
& .\.venv\Scripts\python.exe -X utf8 scripts/status_project.py
```

Le rapport LaTeX se trouve dans `report/main.tex`, sa compilation dans
`report/build/main.pdf`, également copié dans `rapport_technique.pdf` à la racine.
Pour le régénérer depuis les preuves locales :
`python scripts/build_report.py` (Tectonic requis, version portable sous `.tools`).

Après restauration DVC des modèles et disponibilité du moteur Docker :
`docker compose up --build`. Interface : `http://localhost:3000`, Swagger :
`http://localhost:8000/docs`. Le profil `tracking` crée une base MLflow Docker
isolée ; utiliser `scripts/serve_mlflow.py` pour l'historique Windows existant.
Compose utilise par défaut l'export ResNet18 sélectionné
`reviewed_selected_20261127` ; `COLORIZER_EXPORT` permet un autre export explicite.

Les variantes apprises exigent l'export CVAE optionnel et `LATENT_MODEL_PATH`.
Leur curseur reste masqué si ce modèle n'est pas disponible. L'interpolation
est expérimentale ; elle ne garantit pas les couleurs historiques.

La [recette HTTP et navigateur locale](docs/RECETTE_LIVRAISON_2026-11-27.md)
comporte 11 contrôles réussis avec le vrai modèle sélectionné. Elle ne remplace
pas la recette Docker ni le test d'une webcam physique.
