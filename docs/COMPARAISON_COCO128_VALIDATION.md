# Comparaison U-Net / Pix2Pix sur la validation complète

## Conditions effectivement comparées

Les deux familles ont été entraînées pendant dix époques sur les 106 458
images du manifeste train. Résolution 128×128, générateur U-Net à 16 canaux
de base, batch 2, seed 42, Adam à 0,0002, mêmes prétraitements et partitions.
Pix2Pix ajoute un discriminateur PatchGAN et une perte adversariale + 100 × L1.
Chaque checkpoint a été sélectionné sur la MAE ab des mêmes 512 images
de validation interne. Dans les deux cas, le meilleur checkpoint est l'époque 7.

Une évaluation ultérieure, sans entraînement, porte sur les mêmes 11 829
images de validation interne. Cette validation contient les images déjà
utilisées pendant le développement et la sélection ; elle n'est donc pas
un test final indépendant. Les 5 000 images issues de val2017 restent réservées.

| Métrique | U-Net L1 | Pix2Pix |
|---|---:|---:|
| PSNR (dB), plus haut préférable | 23,64594 | 22,74120 |
| SSIM, plus haut préférable | 0,91748 | 0,89898 |
| DeltaE00, plus bas préférable | 9,81321 | 11,07352 |
| MAE ab normalisée, plus bas préférable | 0,06927 | 0,07702 |

Sources locales :

- `reports/metrics/unet_coco128_full_validation_complete.json`
- `reports/metrics/pix2pix_coco128_full_validation_complete.json`
- Dernier run U-Net : `2602a72baf344d8295eee930e9ed9f2d`.
- Dernier run Pix2Pix : `e8d16fe0d91440c3a9ab32519dd1fd41`.

Le candidat retenu selon le critère fixé est U-Net, meilleur sur ces quatre
moyennes. Cette expérience à une seule graine ne démontre pas une supériorité
universelle. LPIPS et FID ne sont pas encore mesurés. Les galeries montrent
encore une forte désaturation pour U-Net et des erreurs de teinte/contour
pour Pix2Pix. Le modèle n'est pas déclaré satisfaisant pour une production.

## Préparation de l'export du candidat

Conserver les sorties smoke. Créer un export dans un nouveau répertoire :

```powershell
.\.venv\Scripts\python.exe -m src.models.export_onnx --checkpoint models/checkpoints/unet_coco128_full_best.pt --output models/export/unet_coco128_epoch7/colorizer.onnx --validation-report reports/metrics/unet_coco128_full_validation_complete.json
```

Le script refuse un export qui écraserait le modèle, ses données externes ou
un fichier metadata.json existant. Si un essai a laissé des fichiers dans ce
répertoire après une erreur, examiner ces fichiers et choisir un nouveau
répertoire pour réessayer ; ne pas les supprimer automatiquement.

L'export teste cinq entrées synthétiques (rampe de luminance, zéro, extrêmes
clair/sombre, aléatoire) sans apprentissage ni accès au test final. Il mesure
ensuite la latence d'inférence CPU après échauffement. Ce temps n'inclut pas
le décodage d'image, le prétraitement Lab, la reconstruction RGB ni le réseau HTTP.
La parité garantit une proximité numérique sur ces entrées, pas la qualité
perceptuelle ni une équivalence sur toute entrée possible.

Les métadonnées incluent époque, checksum du checkpoint, métriques de
sélection, métriques de validation jointes et nombre d'images. Elles listent
les fichiers ONNX et éventuels fichiers `.data` avec leurs checksums ; les
conserver ensemble pour le déploiement. Les anciens rapports de validation
ne contiennent pas de checksum du checkpoint : le champ
`validation_checkpoint_match: path_only_legacy_report` signale que la liaison
au rapport est vérifiée par chemin seulement. Le checksum calculé à l'export
n'est pas présenté comme un checksum calculé au moment de l'évaluation.

Le backend reprend l'identifiant de version des métadonnées, avec le nom du
fichier comme repli pour les anciens exports. L'export ne démarre pas l'API,
ne change pas MODEL_PATH, n'enregistre pas de champion et ne lance pas de
test final. Après vérification de l'export, un essai explicite de l'API pourra
pointer MODEL_PATH vers ce répertoire. L'API actuelle recadre encore en carré
et renvoie la résolution du modèle ; préserver le format original reste un
travail distinct à effectuer et vérifier.
