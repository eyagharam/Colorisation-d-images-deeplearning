# Bilan de la baseline U-Net COCO à 128×128

## Protocole réalisé

- Configuration : `configs/unet_coco128_full.yaml`.
- Train : 106 458 images, seed 42, résolution 128×128, générateur à
  16 canaux de base, batch 2, perte L1 uniforme, Adam à 0,0002.
- Dix époques exécutées sur CPU. Meilleur checkpoint : époque 7, sélectionné
  sur la MAE ab des 512 images de validation interne suivies pendant le train.
- Checkpoint : `models/checkpoints/unet_coco128_full_best.pt`.
- Dernier run : `2602a72baf344d8295eee930e9ed9f2d`, reprenant
  `eda223c5c87e4299b013758a0da6a35b`, lui-même lié au run initial
  `2772915f9d7c4d6d9d6caeb8d0de7ed9`.

## Évaluation sur toute la validation interne

Le checkpoint sélectionné a ensuite été évalué sur les 11 829 images du
manifeste `validation.csv`. Cette étape ne réentraîne pas le réseau.

| Métrique | Valeur |
|---|---:|
| PSNR | 23,64594 dB |
| SSIM | 0,91748 |
| DeltaE00 | 9,81321 |
| MAE ab normalisée | 0,06927 |

Source locale : `reports/metrics/unet_coco128_full_validation_complete.json`.
Le JSON d'évaluation d'origine est ignoré par Git ; les valeurs mesurées sont
conservées dans ce bilan. Ne pas comparer ces chiffres directement à une
évaluation sur seulement 512 ou 256 images. La référence grise sur l'ensemble
des 11 829 images n'a pas encore été mesurée dans ce bilan.

La validation complète contient les images utilisées pendant la sélection
et les pilotes ; elle n'est pas un test final indépendant du développement.
Les 5 000 images de val2017 sont réservées au test final. LPIPS et FID ne
sont pas inclus dans cette évaluation.

Sur les 512 images suivies, le chroma prédit moyen était 6,875 contre 16,156
pour les cibles. La galerie reste fortement désaturée. Les métriques ne
permettent donc pas de déclarer le résultat visuel satisfaisant pour la
démonstration finale. Une seule graine a été utilisée.

## Prochaine comparaison Pix2Pix

Configuration préparée : `configs/pix2pix_coco128_full.yaml`. Elle conserve
les mêmes partitions, limites, résolution, taille du générateur, batch,
graine, learning rate et critère de sélection. Pix2Pix ajoute un PatchGAN et
une perte adversariale avec 100 × L1 ; cette différence est l'intervention
expérimentale. Il démarre depuis l'initialisation aléatoire, sans charger les
poids U-Net. Le nombre effectif d'époques et le temps de calcul seront rapportés.

Mesurer une première époque avant de décider de la suite :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/pix2pix_coco128_full.yaml --epochs 1
```

Le benchmark n'a pas été lancé lors de la préparation de ce document. Si la
première époque est valide et son budget acceptable, une continuation pourra
reprendre le fichier `models/checkpoints/pix2pix_coco128_full_last.pt` avec
`--resume`, et une limite d'époques explicitement choisie. Ne pas relancer
sans `--resume` sur des sorties existantes. Ne pas lancer U-Net en parallèle.

Évaluer ensuite le checkpoint Pix2Pix retenu sur les mêmes 11 829 images
avec le même prétraitement. Les poids, rapports d'exécution et images restent
locaux ou sous stockage d'artefacts ; ils ne sont pas ajoutés à Git.
