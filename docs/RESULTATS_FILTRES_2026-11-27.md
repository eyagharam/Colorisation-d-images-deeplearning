# Résultats après revue du contenu — 27 novembre 2026

Les trois modèles sont figés. La sélection ResNet18 a été enregistrée dans
`selection_before_test.json` avant l'accès aux scores de test : amélioration
requise en MAE sur la validation complète et en LPIPS sur les mêmes 512 images.
Les scores de test ne servent pas à régler les hyperparamètres.

## Validation filtrée complète : 11 823 images

| Modèle | PSNR ↑ | SSIM ↑ | DeltaE00 ↓ | MAE ab ↓ |
|---|---:|---:|---:|---:|
| U-Net | 23,6459 | 0,91748 | 9,8130 | 0,06927 |
| Pix2Pix | 22,7410 | 0,89898 | 11,0733 | 0,07702 |
| U-Net / ResNet18 gelé | 24,0495 | 0,91486 | 9,3348 | 0,06529 |

Sur le tirage commun de 512 images de cette validation, LPIPS-SqueezeNet
v0.1 vaut 0,15982 pour U-Net, 0,17613 pour Pix2Pix et 0,14264 pour ResNet18.
Ce tirage ne doit pas être confondu avec la validation complète ou le préfixe
de 512 images utilisé au suivi des époques.

## Test filtré : 4 997 images

| Modèle | PSNR ↑ | SSIM ↑ | DeltaE00 ↓ | MAE ab ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|
| U-Net | 23,7057 | 0,91817 | 9,8000 | 0,06903 | 0,15674 |
| Pix2Pix | 22,7523 | 0,89902 | 11,0965 | 0,07702 | 0,17284 |
| U-Net / ResNet18 gelé | 24,0766 | 0,91549 | 9,3579 | 0,06528 | 0,13970 |

ResNet18 améliore les erreurs de couleur et LPIPS, mais conserve un SSIM
inférieur à U-Net. Les couleurs restent insuffisamment saturées sur certaines
photos ; les gains moyens ne prouvent pas une qualité professionnelle sur
chaque entrée. Pix2Pix n'améliore pas ces mesures sur le test.

## FID / Inception Score : 2 048 images de validation filtrée

| Source | FID ↓ | IS moyen ↑ | Écart-type des dix groupes |
|---|---:|---:|---:|
| Référence | — | 21,0546 | 1,8287 |
| U-Net | 43,3512 | 16,4289 | 1,2818 |
| Pix2Pix | 41,4982 | 14,8917 | 0,9821 |
| U-Net / ResNet18 gelé | 40,8255 | 17,1927 | 1,0717 |

Ces mesures utilisent les mêmes images et Inception compatible torch-fidelity
(pool3, 2 048 caractéristiques ; logits 1 008 classes pour IS). Le FID à petit
effectif est biaisé. L'écart-type d'IS décrit les dix groupes, pas une
incertitude entre entraînements. Pix2Pix obtient un FID inférieur à U-Net malgré
ses moins bons scores appariés : les métriques ne mesurent pas la même chose.
Ni FID ni IS ne mesure directement la justesse de la couleur conditionnelle.

## Provenance et portée

- Sources locales : `reports/audit/reviewed_evaluation_20261127/validation_*.json`,
  `test_*.json`, `comparison512/summary.json`, `fid2048/summary.json`.
- Manifeste validation SHA256 :
  `c399c27e8740cfe02a559656c4fb2791284fc0ab3f26286417eaaf2f74151e7f`.
- Manifeste test SHA256 :
  `641c9725e179c93d589e9b766916cefbeeec3413d8e58984027dac4e683a8575`.
- Checkpoint ResNet18 sélectionné, époque 4 :
  `bc04ae52d4c4e9b48d24ef6f5563ed355533f6a5a7026bb0c157fa4bcabc5874`.
- Export : `models/export/reviewed_selected_20261127/colorizer.onnx` et son
  fichier de poids externe `.onnx.data`, tous deux nécessaires.
- Parité ONNX/PyTorch : erreur maximale `3,5763e-7` sur cinq sondes ; rapport
  de validation lié au checkpoint par SHA256. Ce contrôle numérique n'est
  pas une évaluation visuelle supplémentaire.

Le filtrage est postérieur aux premières expériences et ne rend pas
rétroactivement indépendante leur sélection de checkpoint. Le train reste
identique (106 458 images), les budgets d'époques diffèrent selon le modèle.
Trois cibles de test connues comme exposées ont été exclues : ces scores
portent sur **4 997 images filtrées**, pas le benchmark officiel de 5 000.
La revue dHash ne garantit pas l'absence de toute autre proximité de contenu.

Les calculs terminés ne prouvent pas la fin des sauvegardes, des opérations
DVC restantes, de Docker ni de la recette navigateur/webcam. La sélection
scientifique ne change pas automatiquement le modèle servi par l'application.
