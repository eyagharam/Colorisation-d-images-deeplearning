# Chaîne MLOps du projet

Ce document décrit comment le modèle passe des données à la production, et comment
chaque étape est versionnée, testée, déployée et surveillée.

```text
 Données COCO ──DVC──► Entraînement ──MLflow──► Registre (candidate)
  (dagshub)          (dvc.yaml, params)     │   runs, métriques     │
                                            │                       ▼ promote.py (règle + trace)
                                            │                 Registre (champion)
                                            ▼                       │ fetch_model.py
                                  Porte de qualité (CI)             ▼
 GitHub ──CI──► lint, 110+ tests, quality gate, DVC metrics    Export ONNX
        └─CD──► build, smoke test, publication GHCR ──► docker compose (API + React)
                                                              │ /metrics
                                                              ▼
                                                  Prometheus + Grafana (alertes, dérive)
```

## 1. Versionnement des données et des modèles (DVC)

- Git ne contient que les pointeurs `.dvc` (hash MD5) des données, manifestes et modèles.
- Stockage distant partagé : `dagshub` (`.dvc/config`). Les identifiants restent dans
  `.dvc/config.local`, jamais commité.
- Récupérer les modèles et manifestes :
  ```powershell
  dvc remote modify dagshub --local user <utilisateur_dagshub>
  dvc remote modify dagshub --local password <jeton_dagshub>
  dvc pull -R models data/processed
  ```
  (`-R` cherche tous les pointeurs `.dvc` dans ces dossiers.) Les images COCO brutes
  (environ 20 Go) sont publiques : elles peuvent être poussées sur DagsHub, ou
  retéléchargées depuis cocodataset.org puis vérifiées par `dvc status`.
- Pipeline `dvc.yaml` : audit, split, puis entraînement U-Net, Pix2Pix et ResNet18. Chaque
  étape d'entraînement suit ses hyperparamètres (`params`) et ses métriques. Les étapes sont
  **gelées** (`frozen: true`) : `dvc repro` ne relance pas des heures de calcul par erreur.
- Commandes à montrer :
  ```powershell
  dvc dag                    # graphe du pipeline
  dvc metrics show           # scores finaux (validation, test, FID/IS)
  dvc params diff HEAD~1     # hyperparamètres modifiés depuis le commit précédent
  ```

## 2. Suivi des expériences et registre (MLflow)

- Chaque entraînement enregistre paramètres, courbes par époque, checkpoint et figures.
- Serveur partagé : `https://dagshub.com/eyagharam/Colorisation-d-images-deeplearning.mlflow`
  (copie de la base locale par `python -m src.ops.sync_mlflow`, rejouable sans doublon).
- Cycle de vie d'un modèle dans le registre :

  | Étape | Script | Effet |
  |---|---|---|
  | Publication | `src/ops/register.py` | nouvelle version, alias `candidate`, preuves SHA256 et DVC jointes |
  | Promotion | `src/ops/promote.py` | alias `champion` **seulement si** la MAE de validation n'est pas moins bonne que le champion actuel et la référence ; décision écrite dans l'expérience `colorization_promotions` |
  | Déploiement | `src/ops/fetch_model.py` | télécharge `nom@champion` en dossier d'export servi par l'API |

  ```powershell
  python -m src.ops.promote --name coco-colorizer-resnet18 --version candidate `
      --baseline coco-colorizer-unet@candidate --reason "Règle de sélection figée avant le test"
  python -m src.ops.fetch_model --name coco-colorizer-resnet18 --alias champion `
      --output models/export/registry_champion
  $env:COLORIZER_EXPORT = "registry_champion"; docker compose up -d
  ```

## 3. Intégration continue (`.github/workflows/ci-tests.yml`)

À chaque push et pull request :

1. Ruff (lint Python), Pytest (tests unitaires, API, registre, monitoring), validation des notebooks.
2. **Porte de qualité** `python -m src.ops.quality_gate` : le modèle sélectionné doit respecter
   les seuils de `configs/quality_gate.yaml` (MAE, ΔE00, LPIPS) et battre l'U-Net de référence,
   sur au moins 4 900 images de test. Sinon la CI échoue.
3. `dvc metrics show` sur les résultats finaux versionnés.
4. Frontend : ESLint, tests, build.

## 4. Déploiement continu (`.github/workflows/docker-build.yml`)

1. Construction des images backend, frontend et MLflow.
2. Validation des fichiers Compose (y compris les profils `monitoring` et `tracking`).
3. **Smoke test** : l'image backend démarre, `/health` répond, `/metrics` est exposé et un
   fichier invalide est refusé (HTTP 400).
4. Sur `main` ou un tag `v*` : publication sur GitHub Container Registry
   (`ghcr.io/eyagharam/colorizer-backend`, `-frontend`, `-mlflow`), tags `sha-xxxxxxx`,
   `latest` et version.

Déployer les images publiées, sans rien construire :

```powershell
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml pull
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml up -d --no-build
```

`IMAGE_TAG=sha-xxxxxxx` déploie exactement un commit ; revenir au tag précédent constitue
le **rollback**.

## 5. Monitoring en production

- L'API expose `GET /metrics` au format Prometheus : requêtes par route et code HTTP,
  durée des requêtes, latence ONNX, colorisations par version de modèle, modèle chargé,
  luminosité des entrées, saturation des sorties, alerte de dérive.
- Aucune image ni nom de fichier n'est exporté : seulement des statistiques.
- Lancer la pile complète :
  ```powershell
  docker compose --profile monitoring up -d
  ```
  - Prometheus : http://localhost:9090 (onglet *Alerts* : API arrêtée, modèle absent,
    latence p95 > 250 ms, taux d'erreur > 5 %, dérive de luminosité).
  - Grafana : http://localhost:3001, tableau de bord « Colorisation - API en production ».
- La dérive compare la luminosité moyenne des 50 dernières images à la référence COCO
  (`reports/data/train_reference_stats.json`). C'est une heuristique simple, documentée comme telle.

## 6. Reproductibilité

| Élément | Où |
|---|---|
| Code | Git (GitHub) |
| Données, manifestes, checkpoints, exports ONNX | DVC (DagsHub) |
| Hyperparamètres | `configs/*.yaml`, suivis par `dvc.yaml` |
| Graine | 42, et états aléatoires sauvegardés dans les checkpoints de reprise |
| Expériences et modèles | MLflow (DagsHub) |
| Environnement d'exécution | images Docker publiées, versions figées dans `backend/requirements.lock` |
