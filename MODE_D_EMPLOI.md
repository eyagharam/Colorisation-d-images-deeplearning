# Guide opérationnel VS Code / PowerShell — Colorisation COCO 2017

## Principes non négociables

Ce projet suit l'Axe 2 du guide : **IA générative en imagerie**. Deux réseaux comparés :
1. U-Net supervisé (L1), baseline ;
2. Pix2Pix conditionnel (U-Net + PatchGAN, GAN + 100 × L1).

Les deux modèles reçoivent **L** et prédisent **ab**, normalisés dans l'espace Lab.
Nous utilisons le dataset réel **COCO 2017** ; les exemples synthétiques de tests ne servent
jamais à établir des conclusions scientifiques.

## 1. Préparer VS Code (Windows)

Installer Python 3.11, VS Code (extensions Python et Jupyter), Git, Docker Desktop, Node.js.
Le projet a été conçu pour l'exécution depuis la **racine** du dossier VS Code.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Pour un GPU NVIDIA, utiliser la commande exacte de https://pytorch.org/get-started/locally/
(adaptée au pilote et à la version de CUDA). Pour un test CPU :

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-mlops.txt
python -m ipykernel install --user --name coco-colorization --display-name "COCO Colorization (.venv)"
python scripts/check_environment.py
python -m pytest -q tests backend/tests
```

Sélectionner ce kernel dans chaque `.ipynb` (en haut à droite de VS Code).

Si PowerShell interdit l'activation, exécuter `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
ou utiliser simplement `.venv\\Scripts\\python.exe` comme interpréteur pour les commandes Python.

## 2. Placer le dataset **déjà téléchargé** (ne pas copier les images plusieurs fois)

```text
data/raw/coco2017/train2017/*.jpg    <- 118 287 images officielles
data/raw/coco2017/val2017/*.jpg      <- 5 000 images officielles
```

La version Kaggle proposée doit être **contrôlée** : mêmes IDs / comptes, absence de fichiers invalides.
Le projet n'inclut aucune image COCO (droits et volume). Ces fichiers doivent être fournis localement.

```powershell
python scripts/check_dataset.py
```

### Séparation : prévenir les fuites de données

- `train2017` → 90 % entraînement et 10 % validation interne (graine 42).
- `val2017` → **test final** ; ne pas consulter ce résultat pour ajuster le modèle.
- Manifests CSV avec chemins de fichiers, sans copier les images.
- Augmentation aléatoire **seulement** dans le jeu d'entraînement.
- Le notebook `01` examine un échantillon ; un audit exhaustif est recommandé avant le vrai train.
- Un contrôle de doublons perceptuels entre ensembles est une extension importante pour les miroirs.

## 3. Exécuter les notebooks **dans l'ordre**

| Ordre | Notebook | Sortie concrète |
|---:|---|---|
| 00 | setup VS Code, Git, DVC, MLflow | diagnostic et tests |
| 01 | audit / EDA COCO | rapport qualité et figures |
| 02 | splits / Lab / DataLoader | trois manifests CSV |
| 03 | U-Net baseline | checkpoints + MLflow |
| 04 | Pix2Pix | checkpoints + MLflow |
| 05 | ablation spectral norm | expérience comparative |
| 06 | évaluation | PSNR, SSIM, DeltaE00, MAE ab (+ LPIPS/FID optionnels) |
| 07 | export ONNX | modèle + parité + latence |
| 08 | MLflow Registry / Git / DVC | rapports et promotion modèle |
| 09 | API FastAPI | tests HTTP / Swagger |
| 10 | React / Docker / CI/CD | intégration complète |
| 11 | rapport / soutenance | rapport Markdown à compléter |

**Mode par défaut :** `MODE='smoke'`, ~32 images à 64x64 et 1 époque ; utile pour déboguer,
mais les sorties sont **NON SIGNIFICATIVES** pour la comparaison scientifique.
Passer ensuite chaque notebook d'entraînement à `MODE='full'` et valider les paramètres
GPU, temps, VRAM et échantillons d'évaluation. Le mode complet peut nécessiter des ressources
importantes sur un PC local.

## 4. Git avancé, DVC et MLOps

```powershell
git init -b main
dvc init
# Versionner les manifests (sorties du pipeline), sans recopier COCO dans Git :
dvc repro split
dvc status
dvc dag
```

**Stockage important :** DVC calcule des hash sur les fichiers de données et peut nécessiter un
cache de plusieurs dizaines de Go. Il faut prévoir l'espace et le remote AVANT de lancer :

```powershell
# EXEMPLE : remote local externe sur un autre volume, à personnaliser
# dvc remote add -d storage D:\\dvc-colorization-cache
# dvc add data/raw/coco2017/train2017
# dvc add data/raw/coco2017/val2017
# dvc push
```

Ne PAS faire `dvc add` des checkpoints produits par une étape DVC :
`train_unet` / `train_pix2pix` les suivent déjà comme sorties de `dvc.yaml`.
Un `dvc repro` sans cible peut entraîner les DEUX modèles et être très long.
Utiliser `dvc repro split`, `dvc repro train_unet`, etc. de manière ciblée.

Convention Git : `main`, `develop`, `feature/data-pipeline`, `feature/unet`,
`feature/pix2pix`, `feature/mlops`, `feature/api`, `feature/frontend`.
Commits conventionnels et Pull Requests après tests automatisés.

### MLflow

L'entraînement écrit dans `sqlite:///mlflow.db` ; visualiser :

```powershell
python scripts/serve_mlflow.py
```

Interface : http://127.0.0.1:5000. Tracer hyperparamètres, courbes par époque,
images, checkpoints, run IDs et sélection sur validation. Enregistrer le modèle final
avec un **alias** `champion`, jamais un modèle smoke.

**Remarque** : les stages MLflow « Production / Staging » des anciennes versions ne sont plus
la stratégie recommandée : utiliser les alias du Registry.

## 5. Entraînements complets depuis le terminal (alternative aux notebooks)

```powershell
python -m src.models.train --config configs/unet.yaml
python -m src.models.train --config configs/pix2pix.yaml
python -m src.models.train --config configs/pix2pix_ablation.yaml
```

Configurations : `configs/*.yaml`. Adapter `image_size`, `batch_size`, `epochs`, `base_channels`,
`max_validation_samples`, en gardant les configurations comparables.
Pour première validation locale :

```powershell
python -m src.models.train --config configs/unet.yaml --smoke --epochs 1 --train-limit 32 --validation-limit 8 --image-size 64 --base-channels 8 --batch-size 2
```

Les checkpoints `*smoke.pt` et rapports correspondants sont isolés des runs complets.

### Reprise du pilote U-Net 128×128

Depuis la racine du projet, démarrer l'expérience dédiée (8 192 images train,
512 images de validation séparées, au maximum 20 époques) :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_128_20.yaml
```

Quand `last_checkpoint` est configuré, chaque époque terminée sauvegarde les
poids, les optimiseurs, le meilleur score, le compteur d'arrêt anticipé et les
états aléatoires. Le fichier `*_best.pt` reste réservé à l'évaluation ; le fichier
`*_last.pt` sert à reprendre. Conserver les deux fichiers ensemble.

Après une interruption et après l'arrêt du processus précédent :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_128_20.yaml --resume models/checkpoints/unet_128_20_last.pt
```

La reprise commence à l'époque suivant la dernière époque sauvegardée ; une
époque interrompue est recalculée. Elle ouvre un nouveau run MLflow avec un lien
`resumed_from_run` vers le run précédent. Les paramètres d'apprentissage et les
manifestes doivent rester identiques. Une expérience déjà terminée ou ayant
atteint son arrêt anticipé n'est pas relancée par cette commande. Pour prolonger
une expérience ayant atteint seulement sa limite d'époques, augmenter `epochs`
dans sa configuration avant de reprendre.

La restauration des états aléatoires a été vérifiée sur CPU, avec
`num_workers=0`, par comparaison avec deux époques continues sur de petites
images synthétiques, pour U-Net et Pix2Pix. Cela ne garantit pas une identité
numérique entre matériels, versions de PyTorch ou configurations de workers.
Les anciens snapshots sans états aléatoires restent lisibles avec un avertissement.
Avec `last_checkpoint`, un lancement sans `--resume` refuse d'écraser des sorties
existantes. Pour une nouvelle expérience, choisir de nouveaux chemins.

## 6. Évaluation, ONNX, registry

```powershell
python -m src.models.evaluate --checkpoint models/checkpoints/unet_best.pt --split validation --limit 512
python -m src.models.evaluate --checkpoint models/checkpoints/pix2pix_best.pt --split validation --limit 512
# Après choix définitif, évaluer UNE SEULE FOIS sur test (avec métriques avancées si installé)
python -m src.models.evaluate --checkpoint models/checkpoints/pix2pix_best.pt --split test
python -m src.models.export_onnx --checkpoint models/checkpoints/pix2pix_best.pt --output models/export/colorizer.onnx
```

**Le modèle à tester/exporter est celui sélectionné sur validation, pas nécessairement Pix2Pix.**
La publication du candidat actuel se fait avec ses preuves complètes :

```powershell
python -m src.ops.register --checkpoint models/checkpoints/unet_coco128_full_best.pt --onnx models/export/unet_coco128_epoch7/colorizer.onnx --validation-report reports/metrics/unet_coco128_full_validation_complete.json --training-report reports/metrics/unet_coco128_full.json
```

Cette commande enregistre l'ONNX sous `coco-colorizer-unet`, alias `candidate`,
et vérifie son rechargement. Elle ne promeut pas le modèle en production.
Une répétition avec les mêmes preuves réutilise la version existante ; un
candidat différent déjà affecté à cet alias n'est pas remplacé automatiquement.
LPIPS et FID nécessitent des packages/poids optionnels, installables par
`python -m pip install -r requirements-metrics.txt`. Un FID sur peu d'images est instable.

### Référence de luminosité et monitoring

Après création des manifests **à partir des images d’entraînement uniquement** :

```powershell
python -m src.data.reference_stats --sample 512
```

L'API journalise sans stocker les images : timestamp, latence, luminosité et chroma moyens.
Après 50 prédictions et si la référence existe, un avertissement heuristique de dérive
pour la luminosité est calculé. Ce signal n'est pas un test statistique formel de dérive.
Fichier local : `reports/monitoring/predictions.jsonl` (hors Git).

## 7. Application / CI

```powershell
# Terminal 1 : FastAPI
python -m uvicorn backend.app.main:app --reload --port 8000
# Terminal 2 : React
cd frontend
npm install
npm run dev
# ou depuis la racine :
docker compose up --build
```

- FastAPI : http://localhost:8000/docs
- React : http://localhost:5173 en dev et http://localhost:3000 dans Docker
- MLflow : http://localhost:5000
- Le serveur renvoie `503` quand le modèle ONNX final n'a pas encore été exporté.

GitHub Actions : Python (tests + Ruff) et build frontend ; build Docker dans workflow séparé.
La suite CI ne doit pas télécharger COCO ni exécuter un entraînement GPU.

## 8. Suivi des résultats et soutenance

Mesurer PSNR ↑, SSIM ↑, LPIPS ↓, DeltaE00 ↓, FID ↓, latence ↓ et mémoire GPU.
Présenter les images de validation et de test, les cas d'échec, limites de la couleur historique,
plus le diagramme DVC, le suivi MLflow et les tests GitHub Actions.

**Barème enseignant :** DL scientifique 6 pts ; MLOps 5 ; Full-stack 5 ; documentation 2 ;
soutenance technique 2. **Pas de slides**, uniquement démonstration et revue de code.

## Limites connues de la livraison (transparence)

- Dataset COCO, checkpoints entraînés, résultats chiffrés et métriques perceptuelles **non fournis**.
- GPU local inconnu : les runs full peuvent être longs et doivent être dimensionnés après audit.
- Le code/les notebooks sont testés statiquement et sur petits échantillons synthétiques ;
  l'entraînement sur COCO complet, l'export ONNX et l'environnement Docker/Windows doivent
  encore être validés sur la machine de l'étudiant.
- Les exemples du frontend sont des illustrations générées pour la démo et pas des images COCO.
- L'extension d'interpolation latente explicitement demandée pour l'Axe 2 reste à concevoir/
  valider avec l'enseignant : le Pix2Pix standard ne possède pas de latent manipulable.
