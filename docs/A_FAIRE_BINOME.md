# Étapes à faire sur le PC qui contient les données et MLflow

Le code MLOps est prêt dans `https://github.com/eyagharam/Colorisation-d-images-deeplearning`.
Il manque seulement des fichiers qui n'existent que sur le PC d'entraînement : modèles,
manifestes et base `mlflow.db`. Ces étapes les publient sur **DagsHub**, un service gratuit
qui fournit un stockage DVC et un serveur MLflow liés au dépôt GitHub.

Durée : environ 30 minutes, plus le temps d'envoi des fichiers.
Ne relancez **aucun entraînement**.

---

## Partie A — Eya (5 minutes, avant le binôme)

1. Aller sur https://dagshub.com et cliquer sur **Sign up → Continue with GitHub** (compte `eyagharam`).
2. **Create → New Repository → Connect a repository → GitHub**, choisir
   `eyagharam/Colorisation-d-images-deeplearning`. Garder exactement ce nom.
3. Sur DagsHub, dans le dépôt : **Settings → Collaborators → Add**, ajouter le compte DagsHub du
   binôme avec le rôle **Write**.
4. Sur GitHub, dans le dépôt : **Settings → Collaborators → Add people**, ajouter le compte GitHub
   du binôme (pour qu'il puisse pousser `dvc.lock`).

Si le nom d'utilisateur DagsHub n'est pas `eyagharam`, remplacer `eyagharam` dans
`.dvc/config` et dans les commandes ci-dessous.

---

## Partie B — Binôme, sur le PC d'entraînement

Toutes les commandes sont pour **PowerShell**, dans le dossier du projet qui contient déjà
`data/`, `models/` et `mlflow.db`.

### B1. Récupérer le nouveau code

```powershell
cd "C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco"
git status                       # doit être propre ; sinon commiter ou mettre de côté avant
git remote add eya https://github.com/eyagharam/Colorisation-d-images-deeplearning.git
git pull eya main
& .\.venv\Scripts\python.exe -m pip install -r requirements-mlops.txt
& .\.venv\Scripts\python.exe -m pytest -q tests backend/tests
```

Tous les tests doivent passer.

### B2. Créer un jeton DagsHub

Sur DagsHub : photo de profil → **Your settings → Tokens → Generate new token**. Copier le jeton.
Il sert de mot de passe pour DVC et pour MLflow. **Ne jamais le commiter ni l'envoyer par message.**

```powershell
$env:DAGSHUB_USER = "<utilisateur_dagshub>"
$env:DAGSHUB_TOKEN = "<jeton_dagshub>"
```

### B3. Envoyer les modèles et les manifestes (DVC)

```powershell
dvc remote modify dagshub --local user $env:DAGSHUB_USER
dvc remote modify dagshub --local password $env:DAGSHUB_TOKEN
dvc status -c -R models data/processed      # liste ce qui manque sur le stockage distant
dvc push -R models data/processed
```

`--local` écrit les identifiants dans `.dvc/config.local`, qui n'est jamais commité.

Facultatif, environ 20 Go et plusieurs heures : `dvc push -R data/raw` envoie aussi les images COCO.

### B4. Promouvoir le modèle retenu dans le registre MLflow

Vérifier d'abord les noms enregistrés :

```powershell
& .\.venv\Scripts\python.exe -c "import mlflow; c=mlflow.MlflowClient('sqlite:///mlflow.db'); [print(m.name, dict(m.aliases)) for m in c.search_registered_models()]"
```

Puis promouvoir ResNet18 (adapter les noms si la commande précédente en affiche d'autres) :

```powershell
& .\.venv\Scripts\python.exe -m src.ops.promote --name coco-colorizer-resnet18 --version candidate `
    --baseline coco-colorizer-unet@candidate `
    --reason "Règle figée avant le test : meilleure MAE sur la validation complète et meilleur LPIPS (selection_before_test.json)"
```

La promotion est refusée si ResNet18 n'est pas meilleur que l'U-Net. C'est voulu.

### B5. Copier l'historique MLflow sur DagsHub

```powershell
$env:MLFLOW_TRACKING_USERNAME = $env:DAGSHUB_USER
$env:MLFLOW_TRACKING_PASSWORD = $env:DAGSHUB_TOKEN
& .\.venv\Scripts\python.exe -m src.ops.sync_mlflow --source sqlite:///mlflow.db `
    --target https://dagshub.com/eyagharam/Colorisation-d-images-deeplearning.mlflow
```

En cas de coupure, relancer la même commande : ce qui est déjà copié est ignoré.

### B6. Versionner les résumés d'entraînement et l'état du pipeline

```powershell
git add reports/metrics/*.json
dvc commit -f train_unet train_pix2pix train_resnet18   # crée dvc.lock sans rien recalculer
git add dvc.lock
git commit -m "Ajoute dvc.lock et les métriques d'entraînement"
git push eya main
```

Si `dvc commit` affiche une erreur, ne pas insister : commiter seulement `reports/metrics/*.json`.
Le fichier `dvc.lock` est un plus, pas une obligation.

### B7. Envoyer le compte rendu à Eya

Copier la sortie des commandes B3, B4, B5 et B6, **sans le jeton**.

---

## Partie C — Vérification sur le PC d'Eya

```powershell
dvc remote modify dagshub --local user <utilisateur_dagshub>
dvc remote modify dagshub --local password <jeton_dagshub>
dvc pull -R models data/processed
$env:MLFLOW_TRACKING_USERNAME = "<utilisateur_dagshub>"; $env:MLFLOW_TRACKING_PASSWORD = "<jeton_dagshub>"
python -m src.ops.fetch_model --name coco-colorizer-resnet18 --alias champion `
    --output models/export/registry_champion `
    --tracking-uri https://dagshub.com/eyagharam/Colorisation-d-images-deeplearning.mlflow
$env:COLORIZER_EXPORT = "registry_champion"
docker compose --profile monitoring up -d
```

Puis ouvrir http://localhost:3000 (application), http://localhost:3001 (Grafana) et la page
MLflow du dépôt DagsHub.
