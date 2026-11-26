# Préparation de la baseline sur toute la partition d'entraînement

Cette étape change la quantité de données ; elle conserve la baseline L1,
le U-Net à 16 canaux de base, la seed 42, le batch 2 et la résolution 128×128.
Elle ne garantit pas une amélioration de la couleur. La configuration dédiée
`configs/unet_coco128_full.yaml` n'a pas été exécutée lors de sa préparation.
Le qualificatif `full` désigne ici la partition train complète, pas la
résolution 256×256 des configurations initiales.

## 1. Vérification des fichiers avant calcul prolongé

Le notebook 01 a contrôlé 500 fichiers de chaque dossier par `verify()`.
Cela ne garantit pas le décodage des pixels de tous les JPEG. Le contrôle
suivant décode une seule image à la fois, sans modifier les fichiers et sans GPU.
Il affiche sa progression toutes les 1 000 images. Sans `--limit`, tous les
fichiers image sont inspectés.

Depuis la racine du projet, exécuter une commande à la fois :

```powershell
.\.venv\Scripts\python.exe -m src.data.audit --input-dir data/raw/coco2017/train2017 --decode-pixels --output reports/data/train_full_decode.json
.\.venv\Scripts\python.exe -m src.data.audit --input-dir data/raw/coco2017/val2017 --decode-pixels --output reports/data/val_full_decode.json
```

Vérifier `pixel_decoding: true`, `invalid_count: 0`, et respectivement
118 287 et 5 000 fichiers trouvés et contrôlés. Si une image est invalide,
le rapport est conservé et la commande retourne un code non nul ; ne rien
supprimer ni modifier les manifestes automatiquement. Examiner le rapport
avant de poursuivre. Les statistiques de dimensions/formats comptent seulement
les images valides. Le contrôle d'intégrité de val2017 ne calcule aucune
métrique de modèle et ne sert pas au choix des hyperparamètres.

Ce contrôle ne prouve ni l'absence de doublons perceptuels ni l'identité
avec une distribution COCO officielle ; les comptes ne suffisent pas à cela.

## 2. Budget et protocole d'entraînement à confirmer après l'audit

- Train : les 106 458 lignes du manifeste train, aucune limite d'échantillons.
- Validation par époque : les mêmes 512 images internes utilisées dans les
  pilotes, pour suivre et sélectionner la baseline. Les 11 829 images de
  validation restent séparées de l'apprentissage.
- Test final : les 5 000 images issues de val2017, sans évaluation avant le
  choix définitif du protocole et du modèle.
- La meilleure époque est sélectionnée par MAE ab interne, avec patience 5.
- Sorties, expérience MLflow et checkpoints distincts des pilotes.
- Figures désactivées pendant l'entraînement ; reprise en fin d'époque.

Une époque du pilote c16 sur 8 192 images a pris environ 3,23 minutes.
La partition complète contient environ 13 fois plus d'images : une extrapolation
brute donne environ 42 minutes par époque et 14 heures pour 20 époques.
La validation a un coût fixe, le débit disque peut changer et la mémoire virtuelle
peut ralentir le calcul ; cette extrapolation reste incertaine. Mesurer la
première époque complète avant de décider de la durée de continuation.

Après validation de l'audit et décision de lancer cette première époque :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_coco128_full.yaml --epochs 1
```

Conserver les fichiers best et last. Pour continuer ensuite jusqu'à la limite
de 20 époques, sans modifier les autres paramètres :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_coco128_full.yaml --resume models/checkpoints/unet_coco128_full_last.pt
```

Une époque interrompue est recalculée. Une nouvelle exécution sans `--resume`
refuse d'écraser des sorties existantes. L'expérience n'est pas ajoutée
automatiquement à `dvc.yaml` : ne pas lancer un `dvc repro` global.

## 3. Analyse après apprentissage

Comparer au gris et aux pilotes sur les mêmes 512 images à 128×128, puis
évaluer le modèle retenu sur l'ensemble de validation interne. Garder la
référence grise, les métriques RGB et Lab, le chroma et les galeries communes.
Documenter la désaturation et toute absence de progrès. Les résultats des
pilotes servent à définir le protocole : cette validation n'est plus une
évaluation indépendante de tous les choix. Le test final reste distinct.
Une comparaison scientifique U-Net/Pix2Pix demandera un protocole comparable
en données/résolution/capacité et, si les moyens le permettent, plusieurs graines.
