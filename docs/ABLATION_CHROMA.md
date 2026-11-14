# Ablation : L1 pondérée par le chroma cible

## Motivation et limites du diagnostic

Les pilotes U-Net à 128×128 ont été entraînés sur 8 192 images et évalués sur
les mêmes 512 images de validation interne. Passer de 8 à 16 canaux de base
réduit la MAE ab de 0,07396 à 0,07320 ; les galeries restent peu colorées.
Le ratio de chroma prédiction/référence mesuré pour le modèle à 8 canaux vaut
environ 0,361 sur 512 images d'entraînement et 0,362 sur la validation.
Cela ne permet pas d'attribuer le défaut exclusivement à la généralisation,
à la capacité ou à la fonction de perte.

Le code actuel utilise une L1 uniforme sur les canaux ab pour la baseline.
Zhang, Isola et Efros (2016), *Colorful Image Colorization*, discutent des
sorties désaturées et proposent une classification des couleurs avec
rééquilibrage : https://arxiv.org/abs/1603.08511.
L'ablation locale ci-dessous est une heuristique de régression différente,
pas une reproduction de leur méthode ni une correction déjà validée.

## Protocole fixé avant exécution

- Référence : `configs/unet_128_c16.yaml`, L1 uniforme.
- Ablation : `configs/unet_128_c16_chroma.yaml`.
- Même générateur, seed 42, partitions, nombre d'images, résolution, batch,
  optimiseur, maximum de 20 époques et patience d'arrêt anticipé de 5.
- Démarrage depuis la même initialisation aléatoire, sans reprendre les poids
  du modèle L1 : changer l'objectif en reprise est refusé.
- Une seule intervention expérimentale : remplacer la L1 d'apprentissage par
  une L1 pondérée par le chroma cible. Les noms des sorties sont distincts.

Pour des canaux ab normalisés par 128, calculer pour chaque pixel
`C = 128 * norm(ab_cible)` puis `w = 1 + 2 * min(C / 40, 1)`.
La perte vaut `mean(w * abs(ab_prédit - ab_cible)) / mean(w)`.
Les poids vont de 1 à 3 ; ils sont issus de la cible, sans gradient et sans
utiliser les images de validation pour estimer une distribution.
Les constantes 2 et 40 sont fixées pour ce premier essai, pas sélectionnées
après comparaison des résultats. Sans option `chroma_weight`, la L1 et ses
gradients restent identiques à la baseline. L'option est limitée au U-Net.

La sélection et l'arrêt anticipé restent fondés sur la MAE ab de validation
non pondérée, pour conserver le critère de sélection de la référence.
`train/generator_loss` devient une perte pondérée et ne doit pas être
comparée directement à la valeur de la L1 d'apprentissage de la référence.
Les métriques de validation restent inchangées et comparables.

## Exécution et évaluation

Depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_128_c16_chroma.yaml
```

Après interruption, avec les deux checkpoints conservés :

```powershell
.\.venv\Scripts\python.exe -m src.models.train --config configs/unet_128_c16_chroma.yaml --resume models/checkpoints/unet_128_c16_chroma_last.pt
```

Comparer sur les mêmes 512 images : PSNR, SSIM, DeltaE00, MAE ab, amplitude
du chroma et mêmes scènes qualitatives. Davantage de chroma ne garantit pas
des couleurs correctes : documenter les erreurs de teinte, débordements et
artefacts. Ne pas appliquer un gain de saturation aux sorties pour cette
comparaison. Le test final officiel reste exclu de la mise au point.
Il s'agit d'un pilote, à répéter avec plusieurs graines avant une conclusion
robuste. Aucun entraînement COCO de cette ablation n'a été exécuté lors de
sa préparation ; les résultats ne sont pas encore disponibles.
