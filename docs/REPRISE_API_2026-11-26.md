# Réparation API et mesures de latence

**État actuel du 27 novembre :** le modèle final sélectionné est ResNet18
époque 4, servi sous Docker sur `http://localhost:3000`. Les 110 tests Python
et les onze contrôles navigateur Docker sont réussis. Pour démarrer ou vérifier
la livraison actuelle, suivre [la recette finale](RECETTE_LIVRAISON_2026-11-27.md).
Les commandes et chiffres ci-dessous conservent l'historique de la réparation.

Suite du diagnostic historique `ETAT_PROJET_2026-11-26.md`.

Suite de cette réparation : `RENDU_IMAGE_ENTIERE.md` décrit la correction
géométrique ultérieure et le bilan actualisé de 50 tests réussis. Les 39 tests
et le recadrage cités ci-dessous décrivent l'étape précédente.

## Cause et correction locale

FastAPI 0.115.0 exige Starlette >=0.37.2,<0.39.0. Le `.venv` héritait de
Starlette 1.10.0 depuis les paquets globaux : l'import des routes échouait
avant la collecte des tests.

Commandes exécutées depuis la racine `colorisation_coco` :

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run --no-cache-dir 'fastapi==0.115.0' 'starlette==0.38.6' 'httpx==0.27.2'
.\.venv\Scripts\python.exe -m pip install --no-cache-dir 'starlette==0.38.6'
.\.venv\Scripts\python.exe -m pytest -q tests backend/tests
```

Seul Starlette 0.38.6 (wheel de 71 Ko) a été installé dans le `.venv`.
L'installation globale n'a pas été supprimée. Les 38 tests existants passent
après réparation. `constraints-api-local.txt` conserve les trois versions
API compatibles utilisées ; ce fichier optionnel ne verrouille pas tout
l'environnement et ne prétend pas sélectionner les versions les plus récentes.

Le `.venv` reste configuré avec `include-system-site-packages = true`.
Pip signale un conflit avec Streamlit global, qui réclame une autre version
de Starlette ; Streamlit ne fait pas partie de cette application. Une future
installation isolée est nécessaire avant de déclarer l'environnement complet
reproductible. Aucun paquet système, PyTorch ou dataset n'a été réinstallé.

## Corrections applicatives

- Le backend expose `X-Inference-Latency-Ms` dans les réponses CORS.
  Un test HTTP vérifie que le frontend d'origine localhost:5173 peut le lire.
- React affiche la durée totale client jusqu'à réception du PNG et la durée
  du seul appel ONNX côté serveur. Une latence serveur absente ne devient
  plus artificiellement zéro.

## Validation du véritable modèle

TestClient charge `models/export/unet_coco128_epoch7/colorizer.onnx` :
version `unet-coco128-epoch7-4d38857f`, CPU, modèle prêt.
`/health`, `/model/metadata`, `/docs`, `/openapi.json`, `/predict` et
`/predict/visualize` répondent en 200. Un faux PNG est rejeté en 400.
Les métriques retournées sont celles de la validation complète de 11 829 images.

L'image synthétique d'entrée 320×180 ressort encore en 128×128 : la correction
géométrique reste à faire. Le test utilise des journaux temporaires et
n'évalue aucune image du jeu de test. Il ne valide pas la qualité visuelle.

La compilation React `npm.cmd run build` réussit. La première tentative a
été bloquée par les permissions du bac à sable d'esbuild ; la relance autorisée
hors du bac à sable a réussi. La démonstration dans un vrai navigateur reste
à effectuer.

Bilan final après correction : Ruff réussi sur `src backend tests scripts`,
13 notebooks validés statiquement par `scripts/validate_notebooks.py`,
**39 tests réussis**, cinq avertissements (import multipart déprécié, PSNR
infini pour deux images identiques et clipping Lab sur données synthétiques).
Le build React final réussit en 2,35 secondes. Aucun notebook d'entraînement
ni entraînement COCO n'a été relancé.

## Vérification manuelle suivante

Redémarrer l'API dans un terminal dédié, depuis la racine du projet :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
$env:MODEL_PATH = 'models/export/unet_coco128_epoch7/colorizer.onnx'
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Dans un autre terminal :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco\frontend'
npm.cmd run dev
```

Ouvrir l'adresse Vite affichée, tester une image et vérifier les deux durées.
Consulter `CONFORMITE_PDF.md` pour la suite selon les deux PDF désormais lus.
