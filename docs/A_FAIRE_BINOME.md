# Étapes à faire sur le PC qui contient les données et MLflow

Le code MLOps est prêt dans `https://github.com/eyagharam/Colorisation-d-images-deeplearning`.
Il manque seulement des fichiers qui n'existent que sur le PC d'entraînement : modèles,
manifestes et base `mlflow.db`. Ces étapes les publient sur **Backblaze B2**, un stockage
compatible S3 gratuit jusqu'à 10 Go, utilisé comme remote DVC.

Durée : environ 30 minutes, plus le temps d'envoi des fichiers.
Ne relancez **aucun entraînement**.

---

## Partie A — Eya (10 minutes, avant le binôme)

1. Créer un compte sur https://www.backblaze.com/sign-up/cloud-storage (offre B2 gratuite).
2. **Buckets → Create a Bucket** :
   - nom : `colorisation-eyagharam` (le nom doit être unique sur tout B2 ; en choisir un autre si refusé) ;
   - **Private** ; le reste par défaut.
   Noter l'**Endpoint** affiché sous le bucket, par exemple `s3.eu-central-003.backblazeb2.com`.
3. **Application Keys → Add a New Application Key** :
   - nom : `dvc` ; accès : ce bucket seulement ; **Read and Write**.
   - Copier tout de suite `keyID` et `applicationKey` : la seconde n'est affichée qu'une fois.
4. Renseigner le bucket dans le dépôt (ces deux valeurs ne sont pas secrètes) :
   ```powershell
   dvc remote modify b2 url s3://<nom_du_bucket>/dvc
   dvc remote modify b2 endpointurl https://<endpoint>
   git add .dvc/config
   git commit -m "Configure le remote DVC Backblaze B2"
   git push eya main
   ```
5. Envoyer `keyID` et `applicationKey` au binôme **en message privé**, jamais dans un commit.
6. Sur GitHub, dans le dépôt : **Settings → Collaborators → Add people**, ajouter le compte GitHub
   du binôme (pour qu'il puisse pousser).

---

## Partie B — Binôme, sur le PC d'entraînement

Toutes les commandes sont pour **PowerShell**, dans le dossier du projet qui contient déjà
`data/`, `models/` et `mlflow.db`. Docker Desktop doit être lancé (étape B5).

### B1. Récupérer le nouveau code

```powershell
cd "C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco"
git status                       # doit être propre ; sinon commiter ou mettre de côté avant
git remote add eya https://github.com/eyagharam/Colorisation-d-images-deeplearning.git
git pull eya main
& .\.venv\Scripts\python.exe -m pip install -r requirements-mlops.txt
& .\.venv\Scripts\python.exe -m pytest -q tests backend/tests
```

Tous les tests doivent passer. Vérifier que `.dvc/config` contient bien le vrai nom du bucket
(et non `BUCKET_A_REMPLACER`) ; sinon Eya n'a pas encore fait l'étape A4.

### B2. Enregistrer les clés B2 (reçues d'Eya)

```powershell
dvc remote modify b2 --local access_key_id "<keyID>"
dvc remote modify b2 --local secret_access_key "<applicationKey>"
```

`--local` écrit les clés dans `.dvc/config.local`, qui n'est jamais commité.

### B3. Envoyer les modèles et les manifestes (DVC)

```powershell
dvc status -c -R models data/processed      # liste ce qui manque sur le stockage distant
dvc push -R models data/processed
```

Ne pas pousser `data/raw` (images COCO, environ 20 Go : trop gros pour l'offre gratuite ;
elles sont publiques et retéléchargeables).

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

### B5. Copier l'historique MLflow dans `tracking/` et le versionner

La base locale référence ses artefacts par des chemins absolus de ce PC (`C:\Users\pc\...`).
On la recopie donc dans le serveur MLflow du projet, qui stocke tout dans le dossier
`tracking/` avec des liens portables ; ce dossier est ensuite envoyé par DVC.

```powershell
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml --profile tracking up -d mlflow
# attendre que http://localhost:5000 s'ouvre dans le navigateur, puis :
& .\.venv\Scripts\python.exe -m src.ops.sync_mlflow --source sqlite:///mlflow.db --target http://127.0.0.1:5000
```

En cas de coupure, relancer la même commande : ce qui est déjà copié est ignoré.
Vérifier dans http://localhost:5000 (onglet *Models*) que `coco-colorizer-resnet18` a l'alias
`champion`, puis :

```powershell
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml --profile tracking stop mlflow
dvc add tracking
dvc push tracking.dvc
```

### B6. Versionner les résumés d'entraînement et l'état du pipeline

```powershell
git add tracking.dvc .gitignore reports/metrics/*.json
dvc commit -f train_unet train_pix2pix train_resnet18   # crée dvc.lock sans rien recalculer
git add dvc.lock
git commit -m "Ajoute l'historique MLflow, dvc.lock et les métriques d'entraînement"
git push eya main
```

Si `dvc commit` affiche une erreur, ne pas insister : commiter sans `dvc.lock`.
Le fichier `dvc.lock` est un plus, pas une obligation.

### B7. Envoyer le compte rendu à Eya

Copier la sortie des commandes B3 à B6, **sans les clés**.

---

## Partie C — Vérification sur le PC d'Eya

```powershell
git pull eya main
dvc remote modify b2 --local access_key_id "<keyID>"
dvc remote modify b2 --local secret_access_key "<applicationKey>"
dvc pull -R models data/processed
dvc pull tracking.dvc
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml --profile tracking up -d mlflow
python -m src.ops.fetch_model --name coco-colorizer-resnet18 --alias champion `
    --output models/export/registry_champion --tracking-uri http://127.0.0.1:5000
$env:COLORIZER_EXPORT = "registry_champion"
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml --profile monitoring --profile tracking up -d --no-build
```

Puis ouvrir http://localhost:3000 (application), http://localhost:5000 (MLflow : expériences
et registre) et http://localhost:3001 (Grafana).
