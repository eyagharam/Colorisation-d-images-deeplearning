# Ablations réellement exécutées — 27 novembre 2026

Ces résultats concernent le tirage historique de 512 images de validation,
seed 42, SHA256 de sélection
`5e00160d2c8c7870fdca0cbc422cc591d825b4b041511e207b4cd6aa7135dd16`.
Ils sont exploratoires et antérieurs au filtrage des doublons. Ils ne doivent
pas être présentés comme des résultats sur le test filtré de 4 997 images.
Chaque comparaison utilise les mêmes références, le même prétraitement
128×128 et LPIPS-SqueezeNet v0.1, sans augmentation en évaluation.

## Encodeur ImageNet contre encodeur aléatoire

Deux pilotes de cinq époques sur 8 192 images, avec encodeur gelé, tête neutre,
mêmes hyperparamètres et seed 42. Les meilleurs checkpoints ont été retenus
sur la MAE du suivi interne de 512 images (un autre ensemble de 512 que le
tirage utilisé ici). Époque choisie : 4 pour ImageNet, 3 pour l'aléatoire.

| Mesure | Aléatoire gelé | ImageNet gelé |
|---|---:|---:|
| PSNR ↑ | 23,1338 | 23,8702 |
| SSIM ↑ | 0,9108 | 0,9104 |
| DeltaE00 ↓ | 10,7625 | 9,5496 |
| MAE ab ↓ | 0,07596 | 0,06852 |
| LPIPS ↓ | 0,18306 | 0,14814 |

Le pilote ImageNet présente une MAE inférieure d'environ **9,79 %** et LPIPS
inférieur d'environ **19,08 %**. Le SSIM est légèrement inférieur. Cela étaye
l'intérêt du transfert sur ce pilote ; une seed ne démontre pas une supériorité
générale. Le préentraînement ImageNet est externe, il n'a pas été réalisé ici.
Durées supplémentaires observées : 35,30 minutes contre 28,82 minutes,
mesurées en conditions de charge différentes, pas comme benchmark contrôlé.

Preuves : `reports/audit/resnet18_pretrained_vs_random512/summary.json` et runs
`5ade94b735b1493786c3fd4857adc183` / `77e7a36af7cf40be97fc58cebc647ac6`,
tous deux `FINISHED` dans MLflow.

## Pix2Pix warm-start avec et sans normalisation spectrale

Les deux générateurs sont initialisés depuis le même U-Net full, SHA256
`4d38857fe288005651ec4897e0d9b6e6707f28d5c65b95cb865056fbe56ec04b`.
Chaque phase adversariale utilise 8 192 images, au plus cinq époques,
patience 3 et seed 42. Les deux runs s'arrêtent à l'époque 4 et retiennent
l'époque 1. Le préentraînement U-Net sur la partition complète fait partie
du coût et de l'exposition aux données ; ce ne sont pas des modèles appris
uniquement sur 8 192 images au total.

| Mesure | Sans SN | Avec SN |
|---|---:|---:|
| PSNR ↑ | 22,3263 | 22,9516 |
| SSIM ↑ | 0,8819 | 0,8915 |
| DeltaE00 ↓ | 11,3963 | 10,6557 |
| MAE ab ↓ | 0,07922 | 0,07499 |
| LPIPS ↓ | 0,16623 | 0,15845 |

La MAE diminue d'environ **5,33 %**, LPIPS de **4,68 %**. Les pertes du
discriminateur passent de 0,4877 à 0,3411 sans SN et de 0,4853 à 0,3621 avec
SN. Ces quatre points ne prouvent pas une convergence minimax ni une absence
de collapse. Une seed et des états aléatoires dépendant de l'architecture
ne permettent pas une conclusion causale universelle.

Sur ce tirage, l'U-Net full de référence reste meilleur en MAE (0,07096)
et LPIPS (0,15732). Le pilote SN ne démontre donc pas une supériorité globale
de Pix2Pix. Par ailleurs, le FID historique du Pix2Pix full est numériquement
inférieur à celui de l'U-Net full (41,37 contre 43,46 sur 2 048 images), ce qui
illustre le désaccord possible entre métriques, sans établir un gain robuste
sur le test filtré. La réévaluation après revue est séparée.

Durées supplémentaires observées : 37,76 minutes sans SN, 21,04 avec SN ;
elles ne suffisent pas à conclure que SN accélère l'apprentissage.
Preuves : `reports/audit/pix2pix_spectral_vs_control512/summary.json` et runs
`30931b61bfc84af4bdb9a5b2eb061e19` / `79238affed554d7a8d786460fcd7a092`.
