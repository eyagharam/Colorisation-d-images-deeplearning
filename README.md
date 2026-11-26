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
