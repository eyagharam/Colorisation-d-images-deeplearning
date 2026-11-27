# Bilan du pilote Pix2Pix initialisé depuis U-Net

Vérification du 26 novembre 2026. **Décision : ne pas prolonger cette configuration
et ne pas remplacer le candidat de l'application par ce pilote.**

## Exécution vérifiée

- Run MLflow : `30931b61bfc84af4bdb9a5b2eb061e19`, statut FINISHED.
- Durée : **37,7559 minutes**, pour quatre époques exécutées.
- 8 192 images train, 512 images internes de suivi, CPU, 128×128, batch 2.
- Initialisation : U-Net full epoch 7, SHA256
  `4d38857fe288005651ec4897e0d9b6e6707f28d5c65b95cb865056fbe56ec04b`.
- Meilleur checkpoint selon MAE : époque 1. Dernier checkpoint : époque 4.
- Patience 3 : les époques 2, 3 et 4 n'améliorent pas la MAE de l'époque 1 ;
  l'arrêt anticipé fonctionne comme prévu.

| Époque | MAE de suivi | DeltaE00 de suivi | Perte G | Perte D |
|---|---:|---:|---:|---:|
| 1 | 0,07844 | 11,3297 | 8,8701 | 0,4877 |
| 2 | 0,08064 | 11,6951 | 9,5010 | 0,4138 |
| 3 | 0,07914 | 11,3029 | 9,7707 | 0,3674 |
| 4 | 0,08055 | 11,5045 | 9,9776 | 0,3411 |

La baisse de la perte du discriminateur et la hausse de celle du générateur
sont compatibles avec un déséquilibre adversarial, sans prouver sa cause
ni établir à elles seules un mode collapse. Les pertes adversariales et L1
du générateur n'ont pas été journalisées séparément dans ce run : elles ne
peuvent pas être reconstituées depuis la seule somme.

Les avertissements Lab signalent un clipping pendant la conversion vers RGB.
Ils ne correspondent pas à un arrêt du calcul ni à une erreur de chargement.
Le clipping reste une limite du rendu des couleurs prédites hors gamut.

## Évaluation indépendante du critère de checkpoint

Les deux snapshots ont été réévalués sur le tirage de développement déjà fixé
de 64 images internes, seed 42. Aucun nouvel entraînement ni test final COCO.
Évaluation CPU, crop central fixe et véritable Lab L, LPIPS-SqueezeNet v0.1
avec les poids déjà présents sur F:. Les moyennes ne sont pas une évaluation
du parcours web pleine image.

SHA256 de la sélection commun aux évaluations :
`876c1c2f3ea06e57aa08b6ee7e3b01d30aa41991b9d4dcfa8a7cb02611b9e322`.
La baseline U-Net est identique, score par score, dans les trois passages.

| Mesure sur le même tirage de 64 images | U-Net source | Pilote best, époque 1 | Pilote last, époque 4 |
|---|---:|---:|---:|
| PSNR | 23,84131 | 22,71486 | 22,66217 |
| SSIM | 0,91866 | 0,88897 | 0,87795 |
| DeltaE00 | 9,48613 | 10,89785 | 10,88802 |
| MAE ab | 0,06938 | 0,07609 | 0,07769 |
| LPIPS-SqueezeNet, plus bas préférable | **0,15791** | 0,16717 | 0,17298 |
| Chroma moyen C* | 7,20459 | 9,50673 | 10,65110 |

Le chroma augmente mais les distances appariées ne dépassent pas le modèle
source. Le best est meilleur que le dernier sur LPIPS ; la sélection MAE ne
masque donc pas, entre ces deux snapshots, un progrès LPIPS du dernier.
Cela ne mesure pas tous les checkpoints intermédiaires et ne constitue pas
une preuve d'impossibilité de toute approche Pix2Pix.

Huit scènes communes sont enregistrées sur deux planches par checkpoint.
Les quatre planches ont été inspectées : taches et débordements rouge/bleu,
dominantes incohérentes sur les visages, objets et meubles ; les couleurs
des références restent mal retrouvées. Le dernier présente notamment des
taches très saturées malgré sa reconstruction structurelle conservée.
Aucune notation humaine numérique n'est inventée.

Sorties locales, exclues de Git :

- `reports/audit/quality_warmstart_pilot_best64_seed42/`
- `reports/audit/quality_warmstart_pilot_last64_seed42/`

## Correction nécessaire pour lire le dernier snapshot

`load_generator` supposait que `model`, `base_channels` et `image_size`
étaient toujours au premier niveau du fichier. Les snapshots de reprise les
conservent dans `config`. Le lecteur accepte maintenant les deux formats.
Il ne présente jamais `best_metrics` de l'époque 1 comme les métriques des
poids du dernier snapshot de l'époque 4. Les fichiers de poids sont inchangés.

Ruff réussi et **68 tests réussis**, cinq avertissements connus, après cette
correction. Un test vérifie les poids chargés, l'époque réellement évaluée,
les métadonnées imbriquées et l'absence de scores de validation fabriqués.

## Suite proposée, sans nouvel entraînement lancé

L'avantage initial du warm-start sur le benchmark scratch ne s'est pas
transformé en amélioration du modèle source sur ce pilote. Conserver ce
résultat négatif comme ablation dans le rapport, avec les baselines originales.
Ne pas allonger aveuglément le nombre d'époques ou augmenter la saturation.

Une autre hypothèse à tester est l'apport d'un encodeur préentraîné dans un
générateur de colorisation, par exemple ResNet18. Les poids ImageNet officiels
font environ **44,7 Mo**, selon la
[documentation torchvision 0.22](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html).
Le paquet torchvision compatible est déjà installé ; les poids de cet encodeur
n'ont pas été téléchargés pour cette vérification.

Cette extension a ensuite été implémentée comme prototype, voir
`EXPERIENCE_RESNET18_ENCODEUR_GELE.md`. Elle préserve l'entrée
Lab L, la sortie ab et les baselines U-Net/Pix2Pix du cadrage. Il faut définir
correctement l'adaptation de l'entrée aux statistiques attendues par l'encodeur,
un décodeur avec connexions de saut, puis tester forme, gradients, mémoire,
latence et export avant tout entraînement long. Un contrôle avec encodeur de
même architecture non préentraîné permettra de distinguer l'effet de la
capacité de celui des poids appris. Le bénéfice perceptuel n'est pas garanti.
Cette piste ne satisfait pas à elle seule l'exigence d'interpolation latente.

Pour limiter le coût local, commencer par un prototype avec encodeur gelé et
un court benchmark, puis décider du budget. Les baselines déjà entraînées
restent disponibles ; le Registry et les serveurs ne sont pas modifiés.
