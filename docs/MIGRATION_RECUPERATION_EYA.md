# Récupération de la migration COCO par Eya

État vérifié le 14 décembre 2026. Aucun entraînement ni nouvelle évaluation scientifique n'est nécessaire.

## Récupérer le code

Dans un **nouveau dossier** pour préserver les travaux locaux éventuels :

```powershell
git clone https://github.com/eyagharam/Colorisation-d-images-deeplearning.git
Set-Location Colorisation-d-images-deeplearning
git switch main
git pull --ff-only origin main
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-mlops.txt
```

Si le commit de finalisation n'est pas encore publié, attendre la levée du blocage GitHub signalé dans le bilan local. Ne pas copier de token ou de mot de passe dans une conversation.

## Configurer Backblaze localement

Le remote public `b2` pointe vers `s3://colorisation/dvc`, endpoint `https://s3.eu-central-003.backblazeb2.com`. Utiliser ses propres identifiants autorisés sur ce bucket. Les deux commandes suivantes demandent les valeurs localement ; elles ne les écrivent pas dans l'historique PowerShell sous forme de commandes littérales. `config.local` est ignoré par Git.

```powershell
$b2KeyId = Read-Host 'Votre keyID Backblaze'
$b2SecureKey = Read-Host 'Votre applicationKey Backblaze' -AsSecureString
$b2Credential = New-Object System.Management.Automation.PSCredential($b2KeyId, $b2SecureKey)
& .\.venv\Scripts\dvc.exe remote modify --local b2 access_key_id $b2KeyId
& .\.venv\Scripts\dvc.exe remote modify --local b2 secret_access_key ($b2Credential.GetNetworkCredential().Password)
Remove-Variable b2Credential,b2SecureKey,b2KeyId
```

Les identifiants restent stockés en clair dans le fichier local DVC, comme le prévoit DVC ; protéger ce fichier et ne pas le publier. Le remote local `completion-backup` de la machine d'origine a été préservé ; il n'est pas nécessaire sur une autre machine.

## Récupérer les artefacts

```powershell
& .\.venv\Scripts\dvc.exe pull -r b2 -R models data/processed
& .\.venv\Scripts\dvc.exe pull -r b2 tracking.dvc
& .\.venv\Scripts\dvc.exe status tracking.dvc
& .\.venv\Scripts\dvc.exe status -c -r b2 tracking.dvc
& .\.venv\Scripts\dvc.exe status -c -r b2 -R models data/processed
```

Ces commandes ciblent uniquement les modèles, les manifestes traités versionnés et l'historique MLflow. Les images COCO brutes ne sont pas dans ce transfert. Les chemins `image_path` des manifestes historiques peuvent référencer le PC d'origine : ils documentent la provenance et ne sont pas requis pour ouvrir MLflow ou exploiter l'export ONNX. Ne pas lancer `dvc repro`.

## Ouvrir MLflow et vérifier le registre

Démarrer Docker Desktop, puis :

```powershell
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml --profile tracking up -d --no-build mlflow
& .\.venv\Scripts\python.exe -c "import mlflow; c=mlflow.MlflowClient(tracking_uri='http://127.0.0.1:5000'); print([(e.name,e.experiment_id) for e in c.search_experiments()]); print([(m.name,dict(m.aliases)) for m in c.search_registered_models()])"
```

Ouvrir <http://127.0.0.1:5000> pour consulter expériences, courbes et artefacts. Le registre attendu est :

- `coco-colorizer-resnet18`, version 1 : `candidate` et `champion`.
- `coco-colorizer-unet`, version 1 : `candidate`.

Le serveur stocke sa base dans `/tracking/mlflow.db` et les artefacts dans `/tracking/mlartifacts`, grâce au montage `./tracking:/tracking`. Les URI de runs et du registre utilisent `mlflow-artifacts:/...`, sans dépendance à un chemin Windows pour charger les modèles. Les paramètres et preuves conservent certains chemins historiques à titre informatif.

## Exploiter le champion

Choisir un dossier d'export neuf, sans remplacer un export existant :

```powershell
& .\.venv\Scripts\python.exe -m src.ops.fetch_model --name coco-colorizer-resnet18 --alias champion --output models/export/registry_champion_20261214 --tracking-uri http://127.0.0.1:5000
$env:COLORIZER_EXPORT = 'registry_champion_20261214'
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml pull backend frontend
docker compose -f docker-compose.yml -f docker-compose.ghcr.yml up -d --no-build backend frontend
```

Application : <http://127.0.0.1:3000> ; API : <http://127.0.0.1:8000/docs>. `fetch_model` effectue un contrôle ONNX sur une entrée synthétique, sans entraînement. Si l'export existe déjà, vérifier son contenu ou choisir un autre nom.

## Périmètre et limites vérifiés

- 37 runs scientifiques : statuts, paramètres, dernières métriques, historique complet de 4 927 points et SHA256 des 95 artefacts de runs comparés entre source et cible. Les 18 fichiers des deux modèles enregistrés ont également été comparés. Aucun écart détecté.
- Les trois runs source de `MLflow Demo` restent exclus de la migration. Deux runs de démonstration résiduels sur la cible sont conservés et exclus du périmètre scientifique.
- La correction de synchronisation crée `sync.state=in_progress` avec l'identité du run et pose `complete` en dernier. Une reprise réutilise le même run, complète les métriques manquantes et recopie les artefacts. Les anciennes copies sans état sont réconciliées en place. Les identités en double et les copies supprimées bloquent explicitement la reprise.
- Cette correction est testée sur des bases temporaires et n'a pas été rejouée sur les 37 runs de production. Les historiques restent inchangés. Ne pas lancer plusieurs synchronisations concurrentes ; l'identité n'a pas de contrainte unique côté MLflow.
- La limite préexistante de 500 Mio par artefact de run reste explicite via `sync.skipped_large_artifacts`. Un état complet signifie que la copie a terminé selon cette politique. Les artefacts manquants lèvent une erreur et laissent le run en attente.
- `dvc.lock` décrit seulement les trois stages d'entraînement et leurs fichiers actuels ; il a été produit par `dvc commit -f`, sans exécuter leurs commandes. Les checkpoints restent versionnés par leurs pointeurs propres.
- Les runs U-Net/Pix2Pix référencent le commit `5b1a44228015646f35cf57d1eece44df2f4fd4aa`, et ResNet18 `03d94b674eab201c6ab1b2f5e1e42eb2de39a7bd`. Les configurations et plusieurs fichiers `src/models` diffèrent désormais. Le verrou n'atteste donc pas du code exact ayant produit les checkpoints historiques.
- Les stages gelés `audit_train`, `audit_test`, `split`, `reference_stats` ne sont pas verrouillés par cette opération. `dvc status` les signale comme modifiés/non enregistrés ; `reports/data/train_reference_stats.json` est absent. Aucun résultat artificiel n'a été créé ; la référence de dérive de luminosité reste indisponible.
- Les résumés d'entraînement portent sur 512 images de validation. La validation complète originale utilise 11 829 images ; la validation revue 11 823 ; le test revu 4 997. Leurs valeurs ne doivent pas être confondues.
- `selection_before_test.json` retient ResNet18 si MAE de validation revue et LPIPS commun sur 512 images s'améliorent face à U-Net. MAE revue : 0,06529213 contre 0,06927030 ; LPIPS commun : 0,14264281 contre 0,15981549. Le test revu donne MAE 0,06527995 et LPIPS 0,13970265. Le SSIM de ResNet18 reste inférieur à celui d'U-Net : le champion n'est pas meilleur sur toutes les métriques.
- La promotion historique utilise la MAE complète originale (0,06529422 contre 0,06927218, gain relatif d'environ 5,74 %). Sa justification mentionne LPIPS, confirmé par la comparaison commune, mais le script de promotion ne contrôle automatiquement que la MAE. La sélection revue conserve sa limite de filtrage de contenu post-hoc ; le test n'est pas le benchmark officiel entier de 5 000 images.
- Le workflow CI exclut les quatre fichiers contenant de l'entraînement ou des rétropropagations de gradients, pour respecter la mission sans entraînement. Les workflows restants valident le code, la qualité déclarée et construisent/publient les images GHCR ; seule leur exécution distante peut attester de leur succès.
- Laisser MLflow arrêté avant de revérifier le snapshot DVC : démarrer le serveur peut modifier la base. Ne pas refaire `dvc add tracking` sans examiner les différences.
