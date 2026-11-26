# État du projet au 26 novembre 2026

Ce commit sauvegarde l'avancement après les entraînements sur toute la
partition train et les évaluations complètes. Il ne constitue pas une
déclaration de livraison finale ou de qualité visuelle satisfaisante.

## Travail conservé

- Décodage complet des 118 287 images de train2017 et des 5 000 images
  de val2017 : aucune image invalide dans les rapports locaux. Un format
  PNG est détecté dans train2017 ; sa provenance reste à documenter.
- U-Net et Pix2Pix : dix époques chacun, 106 458 images train, résolution
  128×128, générateur à 16 canaux de base, batch 2, seed 42, sélection
  sur la MAE ab de 512 images de validation interne.
- Meilleurs checkpoints : époque 7 pour chaque famille. Comparaison
  ultérieure sur les 11 829 images de validation interne ; voir
  `COMPARAISON_COCO128_VALIDATION.md` pour les scores et les limites.
- U-Net reste le candidat retenu selon les métriques calculées, malgré
  des sorties visuellement trop désaturées. LPIPS/FID et test final restent à faire.
- Export ONNX U-Net : `unet-coco128-epoch7-4d38857f`, cinq sondes de parité,
  écart maximal enregistré 6,2771e-7. Checkpoint et fichiers ONNX vérifiés
  par SHA256 au cours du diagnostic du 26 novembre.
- Les métadonnées ONNX séparent les métriques de sélection des métriques
  de validation complète, indiquent la provenance et listent les artefacts.
- Les exports existants sont protégés contre l'écrasement. Le backend
  lit la version du modèle dans ses métadonnées.

## Vérifications actuelles et blocage connu

- Ruff : réussi sur `src backend tests scripts`.
- Structure/syntaxe des 13 notebooks : validée statiquement, sans entraînement.
- Compilation React : réussie localement.
- Tests du cœur : **35 passed**, quatre avertissements non bloquants.
- Suite complète incluant `backend/tests` : **bloquée à la collecte**.

Le blocage actuel est une incompatibilité de dépendances dans l'environnement
local : **FastAPI 0.115.0** est associé à **Starlette 1.10.0**, alors que ses
métadonnées exigent `starlette>=0.37.2,<0.39.0`.

```text
TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'
```

Le `.venv` utilise `include-system-site-packages = true` et hérite donc de
paquets externes. Aucune dépendance n'a été installée ou modifiée pendant
ce diagnostic. Les anciens bilans indiquant 38 tests réussis étaient valides
au moment de leur exécution ; ils ne décrivent plus l'environnement actuel.
Les workflows GitHub du commit antérieur `5b1a442` sont réussis ; cela ne
préjuge pas des workflows du présent commit ni de l'environnement local.

## Prochaines étapes

1. Rétablir un environnement FastAPI/Starlette compatible et reproductible,
   puis refaire passer les tests API et le chargement du véritable ONNX.
2. Tester API/React ensemble ; corriger l'exposition CORS du header de
   latence et le recadrage systématique en carré à la résolution du modèle.
3. Aligner le pipeline DVC sur les configurations et sorties effectivement
   utilisées, enregistrer son état et prévoir la sauvegarde des artefacts.
   `dvc.lock` et remote DVC sont absents ; le cache sur F: reste local.
4. Préparer LPIPS/FID et le test final après fixation du protocole ; contrôler
   le budget de poids à télécharger et de calcul avant exécution.
5. Enregistrer le candidat dans le Registry MLflow (actuellement vide),
   puis décider explicitement de toute promotion.
6. Rendre le moteur Docker accessible et tester les conteneurs avec le
   véritable modèle. Compose pointe encore vers un ancien chemin absent.
7. Générer la référence statistique de monitoring, finaliser le rapport et
   corriger le notebook 11 pour les noms/schémas des rapports actuels.
8. Nettoyer les sorties de crash de noyau conservées dans certains notebooks,
   actualiser les guides et vérifier les exigences des PDF, non présents localement.

## Périmètre de la sauvegarde Git

Les sources, configurations, tests, notebooks et bilans sont versionnés.
Les images COCO, checkpoints, exports ONNX, cache DVC, journaux et base
MLflow sont exclus. Le push GitHub ne sauvegarde donc pas ces artefacts.
Aucun nouvel entraînement, test final, enregistrement de champion ou
déploiement de conteneurs n'a été lancé pour ce commit.
