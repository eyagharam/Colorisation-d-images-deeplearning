# Qualité de colorisation : diagnostic et essai suivant

État du 26 novembre 2026. La priorité redevient la qualité visuelle avant
l'intégration Docker. Les baselines, exports et candidat Registry sont conservés.

**Actualisation : le pilote ci-dessous a été exécuté et évalué. Il ne dépasse
pas l'U-Net source ; ne pas le relancer pour ajouter des époques.** Voir
`BILAN_PIX2PIX_WARMSTART_PILOTE.md` pour les résultats best/last et la suite proposée.

## Comparaison effectivement réalisée

Le nouveau module `src.models.compare_quality` compare, sans entraînement,
les mêmes images pour les niveaux de gris, U-Net et Pix2Pix. Les 64 images sont
tirées uniformément sans remise avec seed 42 à partir des chemins triés du
manifeste de validation. Leur ordre est également fixé. Les 24 premières
images tirées sont présentées sur six planches, sans sélection selon les scores.

Le protocole reprend le crop central fixe, 128×128, Lab L issu de la référence
couleur et aucune augmentation. Il conserve le véritable rendu sRGB du gris
pour la galerie. Il n'évalue pas le nouveau parcours web pleine image ou la
fidélité historique des deux photos personnelles. Le test COCO réservé n'est
pas utilisé. La diversité sémantique n'est pas stratifiée par annotations.

| Mesure, 64 images internes | Gris | U-Net epoch 7 | Pix2Pix epoch 7 |
|---|---:|---:|---:|
| PSNR, dB | 27,0394 | 23,8413 | 22,8316 |
| SSIM | 0,9129 | 0,9187 | 0,9009 |
| DeltaE00 | 10,3978 | 9,4861 | 10,8415 |
| MAE ab normalisée | 0,07934 | 0,06938 | 0,07732 |
| LPIPS-SqueezeNet v0.1, plus bas préférable | 0,21580 | 0,15791 | 0,17538 |
| Chroma prédit moyen C* | 0 | 7,2046 | 6,4826 |
| Ratio des chromas moyens prédiction/référence | 0 | 0,4508 | 0,4056 |
| Pixels avec C* < 5 (%) | 100 | 42,5608 | 53,4410 |

Chroma de référence moyen : 15,9835. Les mesures chromatiques sont calculées
sur les plans Lab ab avant clipping RGB ; elles décrivent les sorties sans
constituer une cible à maximiser. Le PSNR élevé du gris ne signifie pas qu'il
accomplit la tâche de colorisation. LPIPS décrit une distance perceptuelle
appariée ; il ne suffit pas à certifier une couleur plausible.

U-Net est meilleur que Pix2Pix sur ces métriques appariées dans cet échantillon.
Cela ne prouve pas une supériorité sur toutes les scènes. Les sorties sont
encore trop ternes. L'amélioration Pix2Pix observée sur une photo personnelle
ne suffit pas à inverser la sélection du candidat. Aucune promotion n'est faite.

Les six galeries ont été inspectées : dominante chaude fréquente de l'U-Net,
couleurs franches mal retrouvées (oranges, ciel bleu, vêtements rouges),
et teintes locales/contours parfois artificiels pour Pix2Pix. Le fichier
`visual_review.csv` reste vierge : aucune note humaine n'est inventée.

Les deux passages, avec et sans LPIPS, utilisent exactement la même sélection :

- SHA256 du manifeste : `5df7cb2c4c4a9ca18ad476ae5427132e370d7f993f675bddf873a6f2f52fca62`.
- SHA256 de `selection.csv` : `876c1c2f3ea06e57aa08b6ee7e3b01d30aa41991b9d4dcfa8a7cb02611b9e322`.
- SHA256 du résumé avec LPIPS : `d4bacd181bd558727d056819690ceb39035f928deef8b5993bf0b4aa37fe1421`.
- Sorties locales : `reports/audit/quality_validation64_seed42_lpips/`.

Les chemins absolus du CSV de sélection font que son empreinte dépend aussi
de l'emplacement du projet. Le tri, le seed, les identifiants COCO et le
manifeste permettent de retrouver la sélection sur une autre machine.

## LPIPS léger et environnement

Torchvision **0.22.0+cpu** (wheel 1,7 Mo) et LPIPS **0.1.4** (53 Ko) ont été
ajoutés uniquement au `.venv`. PyTorch reste le runtime **2.7.0+cpu** existant.
Les poids SqueezeNet1_1 téléchargés font **4 958 839 octets**, stockés sur :
`F:/Colorisation_COCO/torch-cache/hub/checkpoints/squeezenet1_1-b8a52dc0.pth`.
SHA256 : `b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b`.

Le premier passage du diagnostic n'a téléchargé aucun poids. Le second active
explicitement `--lpips-net squeeze`. La version de la métrique et les versions
de paquets sont consignées dans son résumé. LPIPS-SqueezeNet ne doit pas être
comparé numériquement à des résultats LPIPS-AlexNet ou LPIPS-VGG.
FID n'est pas encore calculé.

Commandes exécutées depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m src.models.compare_quality --output reports/audit/quality_validation64_seed42 --count 64 --gallery-count 24 --seed 42
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps torchvision==0.22.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps lpips==0.1.4
$env:TORCH_HOME = 'F:\Colorisation_COCO\torch-cache'
.\.venv\Scripts\python.exe -m src.models.compare_quality --output reports/audit/quality_validation64_seed42_lpips --count 64 --gallery-count 24 --seed 42 --lpips-net squeeze
```

Ces installations sans dépendances ont été précédées du contrôle des paquets
requis déjà présents ; elles ne sont pas une procédure d'installation complète.
`requirements-perceptual-cpu.txt` décrit le sous-ensemble CPU compatible.
Une simulation pip avec la contrainte initiale `torch==2.7.0+cpu` a commencé
à récupérer un wheel de 215,1 Mo : elle a été interrompue, sans installation.
La métadonnée du paquet installé est `2.7.0`, malgré le suffixe CPU du runtime.
La contrainte a été corrigée et vérifiée hors ligne avec
`pip install --dry-run --no-index --no-deps -r requirements-perceptual-cpu.txt`.

Les avertissements `pretrained`/`weights` proviennent de l'API historique de
LPIPS ; le contrôle runtime vérifie une distance nulle pour deux images identiques.
Les avertissements Lab concernent des couleurs hors gamut remises dans l'espace RGB.

## Essai préparé : initialiser Pix2Pix avec l'U-Net appris

Hypothèse à tester : une initialisation de reconstruction déjà apprise peut
être un meilleur départ que l'initialisation aléatoire du générateur GAN.
Ce n'est pas une preuve que la capacité sémantique ou la perte sont corrigées.
Cette voie conserve l'architecture U-Net/PatchGAN des PDF et utilise les poids
déjà disponibles, sans téléchargement supplémentaire.

`init_generator` copie uniquement les tenseurs du checkpoint U-Net. Le GAN
démarre une nouvelle expérience à l'époque 1 : discriminateur neuf, optimiseurs
neufs, aucun ancien score importé. La résolution et les canaux doivent correspondre.
Le chargement n'avance pas l'état aléatoire ; l'origine, son époque et son SHA256
sont journalisés dans MLflow et conservés dans les checkpoints et le rapport.

Cela diffère de `--resume`, qui reprend les deux réseaux, les optimiseurs et
les états aléatoires. En reprise, la source n'est pas rechargée ; sa provenance
conservée est réutilisée. Changer `init_generator` en reprise est refusé.

Deux configurations distinctes sont prêtes :

- `configs/pix2pix_warmstart_benchmark.yaml` : U-Net full epoch 7 en initialisation.
- `configs/pix2pix_scratch_benchmark.yaml` : contrôle avec générateur aléatoire.

Même seed 42, 512 images train, 64 images de validation de suivi, 128×128,
16 canaux, batch 2, Adam 0,0002, GAN + 100×L1, une époque. Les 64 images de
suivi sont le préfixe habituel du manifeste, distinct du tirage du diagnostic.
Les résultats ne doivent pas être mélangés directement entre ces deux ensembles.
Le passage de diagnostic fixé à seed 42 permettra ensuite une comparaison commune.

Le modèle initial U-Net a déjà appris sur 106 458 images : on ne présentera
pas le warm-start comme un modèle entraîné uniquement sur 512 images, ni
comme une comparaison à budget total identique. Le contrôle isole l'effet
de l'initialisation à nombre égal de mises à jour GAN, en explicitant ce précoût.

### Étape manuelle suivante

Ne lancer qu'une première époque pour mesurer le coût réel, dans un terminal
libéré des serveurs inutiles sur cette machine à mémoire limitée :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -m src.models.train --config configs/pix2pix_warmstart_benchmark.yaml
```

Cette époque est un contrôle de comportement et de durée, pas une promesse
de résultat final. Le script refuse d'écraser ses sorties existantes.
Après mesure, exécuter le contrôle scratch si le budget le permet, comparer
les deux sur la même sélection et décider d'un pilote plus long.
Tout entraînement GPU long reste soumis à accord. Aucun entraînement COCO
n'a été lancé par l'assistant pour préparer cet essai ; seuls les tests unitaires
sur images synthétiques ont effectué de minuscules mises à jour temporaires.

## Références

- [LPIPS, dépôt des auteurs](https://github.com/richzhang/PerceptualSimilarity) :
  variantes AlexNet, VGG et SqueezeNet, usage avec tenseurs RGB dans [-1,1].
- [Versions PyTorch/Torchvision](https://pytorch.org/get-started/previous-versions/#v270) :
  association 2.7.0 / 0.22.0.
- [SqueezeNet torchvision 0.22](https://raw.githubusercontent.com/pytorch/vision/v0.22.0/torchvision/models/squeezenet.py) :
  définition des poids ImageNet employés pour la distance perceptuelle.

Ces références justifient le protocole de mesure ; elles ne démontrent pas
que notre initialisation proposée améliorera la qualité.

## Vérification finale

Ruff réussi sur `src backend tests scripts` ; **67 tests réussis**, cinq
avertissements connus ; les 13 notebooks sont validés statiquement.
Les tests couvrent notamment la sélection stable, la protection des sorties,
la normalisation RGB de LPIPS, le transfert exact des poids et l'égalité
entre un entraînement synthétique continu et sa reprise après warm-start.
Le véritable checkpoint U-Net a été chargé à titre de précontrôle : résolution,
canaux et SHA256 compatibles ; sorties du benchmark encore absentes.
Les deux configurations ne diffèrent que par les noms de sorties/expériences
et l'initialisation du générateur. Aucun modèle COCO n'a été entraîné ici.

## Résultat du benchmark exécuté ensuite par l'utilisateur

Le run `5a739c0d289a48d89cbaa3964bfae3a5` est FINISHED. Durée MLflow :
**21,096 secondes** (0,3516 minute). Une époque GAN sur 512 images train et
64 images du préfixe de validation ; initialisation U-Net epoch 7 confirmée
par SHA256. Le meilleur et le dernier checkpoint existent. Sur le préfixe,
MAE ab = 0,07191 et DeltaE00 = 10,3908.

L'assistant a ensuite effectué uniquement l'évaluation figée, sur le tirage
commun de 64 images seed 42, avec les poids LPIPS déjà présents sur F: :

```powershell
$env:TORCH_HOME = 'F:\Colorisation_COCO\torch-cache'
.\.venv\Scripts\python.exe -m src.models.compare_quality --pix2pix models/checkpoints/pix2pix_warmstart_benchmark_best.pt --output reports/audit/quality_warmstart_epoch1_validation64_seed42 --count 64 --gallery-count 24 --seed 42 --lpips-net squeeze
```

| Tirage commun, 64 images | U-Net source | Pix2Pix full précédent | Pix2Pix warm-start, époque 1 |
|---|---:|---:|---:|
| LPIPS-SqueezeNet v0.1 | 0,15791 | 0,17538 | 0,17443 |
| DeltaE00 | 9,4861 | 10,8415 | 10,0508 |
| MAE ab | 0,06938 | 0,07732 | 0,07171 |
| Chroma moyen | 7,2046 | 6,4826 | 9,2570 |

Le warm-start n'améliore pas encore le modèle U-Net source sur ces mesures.
La faible différence LPIPS avec l'ancien Pix2Pix ne démontre pas un progrès
généralisable. La première planche inspectée montre plus de chroma mais aussi
des taches rouges sur des zones inadéquates ; ce n'est pas un candidat validé.
L'ancien Pix2Pix full n'est pas un contrôle à budget comparable de cette époque.

Prochain contrôle manuel, une époque sur les mêmes 512/64 images, avec les
mêmes réglages mais un générateur aléatoire :

```powershell
& .\.venv\Scripts\python.exe -m src.models.train --config configs/pix2pix_scratch_benchmark.yaml
```

Ce contrôle a ensuite été exécuté par l'utilisateur ; résultat vérifié ci-dessous.

## Contrôle scratch et pilote limité

Run scratch `f6724342c087407cb880ce958a00e61e` : FINISHED,
**51,419 secondes**, une époque. Les paramètres MLflow sont identiques à ceux
du benchmark warm-start, hors noms d'expérience/sorties et poids initiaux.

| Validation de suivi, mêmes 64 images du préfixe | Scratch | Initialisation U-Net |
|---|---:|---:|
| PSNR | 20,11957 | 22,87645 |
| SSIM | 0,70806 | 0,91178 |
| DeltaE00 | 15,67545 | 10,39080 |
| MAE ab | 0,11687 | 0,07191 |

La MAE est environ 38,5 % plus basse avec l'initialisation U-Net après cette
seule époque. Cela confirme un avantage initial de reconstruction dans ce
protocole. Cela ne démontre ni une supériorité finale, ni une convergence plus
rapide à budget total égal : le préentraînement U-Net est un coût supplémentaire.
Les durées différentes ne sont pas interprétées comme un gain de vitesse
intrinsèque ; les conditions de charge et de cache de la machine peuvent varier.

Une configuration de pilote est préparée dans
`configs/pix2pix_warmstart_pilot.yaml` : **8 192 images train, 512 images de
suivi, cinq époques au maximum, patience 3**, même architecture et même
objectif GAN + 100×L1. Les sorties sont distinctes. Elle repart du checkpoint
U-Net full original, avec de nouveaux discriminateur et optimiseurs.
Changer la taille du sous-ensemble empêche de reprendre directement le
benchmark : il s'agit d'une nouvelle expérience, pas de `--resume`.

Estimation de planification très grossière : les benchmarks de 512 images
ont pris 21 à 51 secondes. Une simple mise à l'échelle par 16 suggère environ
6 à 14 minutes par époque sur 8 192 images, soit **30 à 70 minutes** pour cinq
époques, avant variation de charge et de coût de validation. Ce n'est pas
un engagement de durée ; la première époque du pilote donnera une meilleure mesure.

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -m src.models.train --config configs/pix2pix_warmstart_pilot.yaml
```

Le pilote n'est pas lancé par l'assistant. Après son exécution manuelle,
comparer le meilleur et le dernier checkpoint sur la sélection fixe, avec
LPIPS et les galeries, avant de décider de toute extension ou export.
La sélection interne du checkpoint best reste la MAE ab ; elle ne doit pas
être assimilée à une sélection optimale selon la qualité perceptuelle.
On ne passe à un entraînement complet prolongé que si les sorties et mesures
justifient de poursuivre. Aucune amélioration de couleur n'est garantie.
