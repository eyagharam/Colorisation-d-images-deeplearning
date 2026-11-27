# Publication du candidat dans MLflow Registry — 26 novembre 2026

## Résultat vérifié

| Élément | Valeur |
|---|---|
| Registry | Base locale `sqlite:///mlflow.db` |
| Modèle enregistré | `coco-colorizer-unet` |
| Version | `1` |
| Alias | `candidate` |
| URI | `models:/coco-colorizer-unet@candidate` |
| Run de publication, FINISHED | `e59480e12a6f4765bcec5bc2e6764c87` |
| Run d'entraînement source, FINISHED | `2602a72baf344d8295eee930e9ed9f2d` |
| Époque du checkpoint retenu | 7 |
| SHA256 du checkpoint | `4d38857fe288005651ec4897e0d9b6e6707f28d5c65b95cb865056fbe56ec04b` |
| Entraînement | 106 458 images, entrée 128×128 |
| Sélection du checkpoint | MAE ab sur 512 images internes |
| Validation complète | 11 829 images internes |
| Statut de préparation à la production | `production_ready=false` |

L'objet enregistré est un **MLflow Model au format ONNX**, avec signature
et environnement de dépendances ONNX/ONNX Runtime/NumPy versionnées. Son
contrat tensoriel est `L` normalisé float32 `(1,1,128,128)` vers `ab` normalisé
`(1,2,128,128)`. Il ne reçoit pas directement un upload PNG/JPEG et n'embarque
pas le wrapper de reconstruction pleine image du backend.

L'API continue de charger le fichier donné par `MODEL_PATH`. L'enregistrement
dans le Registry ne change pas automatiquement le modèle servi.

## Métriques attachées au run de publication

| Métrique | Sélection, 512 images | Validation complète, 11 829 images |
|---|---:|---:|
| PSNR | 23,33672 | 23,64594 |
| SSIM | 0,91505 | 0,91748 |
| DeltaE00 | 9,81549 | 9,81321 |
| MAE ab normalisée | 0,07071 | 0,06927 |

Les préfixes MLflow `selection_validation/` et `validation_full/` séparent
ces deux périmètres. Ce sont des mesures du protocole d'évaluation à
prétraitement fixe, pas du nouveau rendu pleine image. Le test final de
5 000 images, LPIPS et FID restent à effectuer. La désaturation reste visible.
Cette publication intermédiaire ne constitue pas une promotion Production
ou Staging au sens de la livraison finale demandée par le guide.

## Contrôles et traçabilité

Le script `src/ops/register.py` vérifie avant publication les empreintes
SHA256 du checkpoint, de l'ONNX, de ses données externes et du rapport de
validation. Il contrôle aussi les métriques, le comptage des images et les
pointeurs DVC (MD5 fichier et arborescence du dossier exporté).

Il refuse un rapport d'entraînement différent du modèle full sélectionné.
Le run source doit être FINISHED, déclarer le mode full et contenir la MAE
de validation de l'époque sélectionnée. Les données des anciens runs
d'entraînement ne sont pas réécrites.

Le nouveau run conserve le checkpoint, les pointeurs DVC, les deux rapports,
les métadonnées de l'export, le script de publication et un JSON de provenance.
Ce JSON consigne le commit Git `03d94b674eab201c6ab1b2f5e1e42eb2de39a7bd`,
`git_dirty=true` et l'empreinte du script exécuté : les nouvelles sources de
publication n'étaient pas encore commitées lors de cet enregistrement.
Le rattachement du rapport historique au checkpoint reste étiqueté
`path_only_legacy_report`, sans inventer une preuve SHA256 absente du rapport.

Une publication répétée avec les mêmes preuves réutilise la version existante.
Un candidat différent déjà affecté à l'alias n'est pas remplacé automatiquement.
Ce workflow accepte uniquement l'alias `candidate` ; une promotion est une
décision séparée, après évaluation et validation du candidat.

## Commandes exécutées et validation

Depuis la racine `colorisation_coco` :

```powershell
.\.venv\Scripts\python.exe -m ruff check src backend tests scripts
.\.venv\Scripts\python.exe -m pytest -q tests backend/tests
.\.venv\Scripts\python.exe scripts/validate_notebooks.py
.\.venv\Scripts\python.exe -m dvc status models/checkpoints/unet_coco128_full_best.pt.dvc models/export/unet_coco128_epoch7.dvc
.\.venv\Scripts\python.exe -m src.ops.register --checkpoint models/checkpoints/unet_coco128_full_best.pt --onnx models/export/unet_coco128_epoch7/colorizer.onnx --validation-report reports/metrics/unet_coco128_full_validation_complete.json --training-report reports/metrics/unet_coco128_full.json
```

- Ruff réussi, **59 tests réussis**, cinq avertissements déjà connus.
- Les 13 notebooks sont validés statiquement ; aucun entraînement relancé.
- Les tests Registry utilisent une base SQLite temporaire : preuves modifiées
  refusées, promotion champion refusée, rechargement et répétition sans doublon.
- Un premier test révélait que MLflow renvoyait un numéro de version numérique ;
  les résultats publics du script sont désormais normalisés en chaînes.
- Publication réelle : ONNX empaqueté rechargé avant création de la version.
- Contrôle après publication : `mlflow.pyfunc.load_model` via l'alias candidate,
  sonde aléatoire déterministe, écart maximal **0,0** par rapport à l'ONNX local.
- Deuxième publication réelle : version 1 réutilisée, une seule version et un
  seul run dans l'expérience `colorization_registry`.
- Preuve locale détaillée : `reports/audit/registry_candidate_v1.json`, exclue de Git.

La cellule de publication du notebook 08 utilise maintenant ce même workflow,
avec `REGISTER_CANDIDATE=False` par défaut. Ses anciennes sorties de crash dans
la cellule modifiée ont été retirées ; les autres cellules n'ont pas été exécutées.

## Ouvrir l'interface

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe scripts/serve_mlflow.py
```

Ouvrir `http://127.0.0.1:5000`, rubrique **Models**, puis
`coco-colorizer-unet`, version 1. Les métriques et preuves sont également
accessibles dans l'expérience `colorization_registry`.

L'interface peut démarrer dans l'espace **GenAI** : sélectionner **Model training**
dans la barre latérale pour accéder à la rubrique Models du projet de vision.

Sous Windows, le lancement utilise un seul worker et corrige les types MIME
JavaScript/CSS dans les processus Python MLflow. La correction est locale au
lanceur ; elle ne modifie pas le registre Windows. Voir `MLFLOW_UI_WINDOWS.md`.

La base MLflow et ses artefacts restent locaux et exclus de Git. Les pointeurs
DVC ne sauvegardent pas cette base : prévoir sa sauvegarde avec les artefacts
pour retrouver le Registry sur une autre machine.

Prochaine étape d'intégration : Docker Compose doit charger le véritable
export et le moteur Docker local doit être accessible. Une promotion et un
push GitHub ne sont pas effectués par cette publication.
