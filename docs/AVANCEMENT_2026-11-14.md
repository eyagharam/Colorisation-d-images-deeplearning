# Avancement expérimental au 14 novembre 2026

Le pipeline a été vérifié sur CPU sous Windows avec COCO 2017. Les expériences ci-dessous sont des diagnostics et pilotes, pas des entraînements complets ni des résultats sur le test final.

## Protocole et résultats conservés

- Split : 106 458 images train, 11 829 de validation interne, 5 000 images de test final issues de val2017.
- L’audit initial a vérifié 500 fichiers par dossier, sans image invalide détectée dans cet échantillon ; ce n’est pas une vérification exhaustive des pixels.
- Les diagnostics overfit évaluent les images utilisées pour apprendre. Ils ne mesurent pas la généralisation.
- Les références grises doivent être recalculées sur les mêmes images et à la même résolution pour chaque comparaison.

| Rapport | Mode | Train | Évaluation | Meilleure époque | PSNR | SSIM | DeltaE00 | MAE ab |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pix2pix_pilot_30.json | pilot | 1024 | 256 | 14 | 22.41540 | 0.88144 | 11.78558 | 0.08116 |
| pix2pix_spectral_validation_smoke.json | smoke | 32 | 8 | 1 | 17.06993 | 0.59419 | 20.18978 | 0.19085 |
| pix2pix_validation_smoke.json | smoke | 32 | 8 | 1 | 17.03574 | 0.59342 | 20.18669 | 0.19048 |
| unet_128_20.json | pilot | 8192 | 512 | 18 | 23.10075 | 0.91364 | 10.29793 | 0.07396 |
| unet_128_c16.json | pilot | 8192 | 512 | 19 | 23.10772 | 0.91334 | 10.23585 | 0.07320 |
| unet_128_c16_chroma.json | pilot | 8192 | 512 | 17 | 22.95736 | 0.91100 | 10.51635 | 0.07355 |
| unet_benchmark_128.json | benchmark | 8192 | 512 | 1 | 22.76174 | 0.90473 | 10.92243 | 0.07752 |
| unet_overfit.json | overfit | 8 | 8 | 100 | 21.96192 | 0.83519 | 12.44392 | 0.08676 |
| unet_overfit_nodropout.json | overfit | 8 | 8 | 98 | 22.42573 | 0.82346 | 11.87775 | 0.08056 |
| unet_overfit_nodropout_500.json | overfit | 8 | 8 | 499 | 28.45556 | 0.92201 | 5.20224 | 0.03534 |
| unet_pilot.json | pilot | 1024 | 256 | 10 | 23.26487 | 0.91397 | 10.60277 | 0.07478 |
| unet_pilot_30.json | pilot | 1024 | 256 | 27 | 23.41275 | 0.91628 | 10.39755 | 0.07383 |
| unet_validation_smoke.json | smoke | 32 | 8 | 1 | 16.85583 | 0.58547 | 20.37888 | 0.19467 |

Les JSON sources des résultats (dont les run IDs MLflow) sont regroupés dans `resultats_experiences_2026-11-14.json`. Les checkpoints ne sont pas inclus dans Git.

## Constats et limites

- Les essais smoke ont validé les chaînes de calcul, pas la qualité scientifique.
- Sur huit images, U-Net sans dropout apprend après 500 époques (PSNR 28,46 ; DeltaE00 5,20), mais ce résultat ne se généralise pas directement.
- Sur les pilotes, les prédictions restent trop peu colorées. Le U-Net L1 à 16 canaux et 128×128 a la meilleure MAE ab parmi les variantes comparées sur ces mêmes 512 images ; le PSNR reste inférieur à la référence grise.
- L’ablation L1 pondérée par chroma n’a pas amélioré les quatre métriques par rapport à cette référence U-Net L1 ; elle est conservée comme résultat négatif.
- Le pilote Pix2Pix à 64×64 et 1 024 images ne peut pas être directement comparé aux expériences U-Net à 128×128 et 8 192 images.
- Les figures de six scènes illustrent des cas sélectionnés, pas une mesure exhaustive.
- Une seule graine a été utilisée : aucune estimation d’incertitude ni conclusion de supériorité générale n’est établie.

## Validation technique et travail restant

- Tests CPU : reprise U-Net/Pix2Pix et L1 pondérée, compatibilité des snapshots, isolation des tests API vis-à-vis de MODEL_PATH.
- Un modèle smoke a été exporté avec parité ONNX/PyTorch (écart maximal enregistré : environ 1,94e-7). Aucun ONNX final n’est livré.
- Frontend React compilé localement ; API testée sans modèle et avec un ONNX smoke. Cela ne constitue pas une validation de production.
- La configuration Docker Compose a été validée, pas le déploiement complet.
- Les images COCO sont référencées par les fichiers .dvc ; le cache local est sur F:. Aucun remote DVC de sauvegarde n’est encore documenté/configuré.
- Le pipeline dvc.yaml n’a pas encore produit de dvc.lock ; aucun dvc repro global n’est nécessaire pour sauvegarder ce progrès.
- Entraînements complets COCO, LPIPS/FID, évaluation finale, Registry champion et livraison du modèle final restent à réaliser.

## Reproduire les diagnostics

Les configurations sont dans `configs/`. Le notebook `notebooks/12_diagnostic_apprentissage.ipynb` charge explicitement un seul checkpoint et son manifeste, puis calcule métriques, chroma et galerie sans entraînement. Les datasets et checkpoints doivent être disponibles localement. Le notebook de travail original dans le dossier parent .vscode reste conservé.
