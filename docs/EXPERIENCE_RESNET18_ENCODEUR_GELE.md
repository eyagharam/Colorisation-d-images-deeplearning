# U-Net avec encodeur ResNet18 gelé : prototype et premier essai

Préparé le 26 novembre 2026, après le pilote Pix2Pix warm-start sans gain.
Cette extension complète les baselines U-Net et Pix2Pix du cadrage ; leurs
poids, configurations et résultats restent disponibles. Ce n'est pas encore
un modèle de colorisation validé, ni une reproduction de résultats publiés.

## Hypothèse et architecture

Hypothèse : des caractéristiques visuelles préentraînées peuvent fournir
un meilleur départ au décodeur que l'initialisation aléatoire. Le gain de
couleur ou de réalisme reste à démontrer sur la validation.

Le contrat reste **Lab L normalisé, N×1×H×W, vers ab normalisé, N×2×H×W**.
Résolution minimale 64 ; dimensions multiples de 32.

1. Inversion du Lab L vers un gris sRGB neutre, puis répétition sur trois
   canaux et normalisation ImageNet. Répéter directement le Lab L comme s'il
   s'agissait de pixels sRGB donnerait une entrée mal normalisée.
2. Encodeur ResNet18 sans tête de classification, avec cinq niveaux de
   caractéristiques. Les statistiques BatchNorm préentraînées sont conservées.
3. Quatre remontées de décodeur et connexions de saut, puis sortie tanh à deux
   canaux. `base_channels=16` règle la largeur du décodeur.

Dans la configuration initiale, l'encodeur est **gelé** : pas de gradient
sur ses paramètres et pas de mise à jour des moyennes/variances BatchNorm,
y compris après `model.train()`. Le décodeur apprend avec L1, sans adversaire
dans ce premier essai. La fabrique supporte aussi ce générateur pour Pix2Pix,
mais sa combinaison avec le GAN ne doit être testée qu'après validation de
la reconstruction. L'exigence d'interpolation latente n'est pas résolue par
cette modification.

Architecture sérialisée : `generator_arch: resnet18_unet` ; famille de ce
premier essai : `model: unet`. Les anciens checkpoints sans ce champ restent
chargés comme `generator_arch: unet`.

## Ressources : mesures de prototype, pas résultats de qualité

Sur cette machine, avec poids aléatoires, entrée 1×1×128×128, CPU à un thread :

- Paramètres totaux : **12 744 226**.
- Paramètres entraînables avec encodeur gelé : **1 567 714**.
- Passage avant médian indicatif : environ **51 ms**, sur huit répétitions
  après deux passages de chauffe. Ce n'est pas une estimation du coût d'une époque.
- RSS du processus de mesure : environ **412 Mio**, bibliothèques incluses.
  Ce n'est pas un pic mémoire d'entraînement ou une garantie de consommation.

Preuve locale : `reports/audit/resnet18_prototype_checks.json`, exclue de Git.
La première époque manuelle donnera un coût réel. Le modèle complet est
sensiblement plus volumineux que le générateur original à un million de paramètres.

## Poids externes : commande manuelle distincte

Les poids officiels concernent **l'encodeur de reconnaissance ImageNet**,
pas un système complet déjà entraîné pour la colorisation. Le décodeur
est initialisé aléatoirement et doit apprendre sur COCO.

Fichier officiel : `resnet18-f37072fd.pth`, environ 44,7 Mio selon la
[documentation torchvision 0.22](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html).
Source : `https://download.pytorch.org/models/resnet18-f37072fd.pth`.

**Aucun téléchargement automatique pendant l'entraînement.** Le chargeur
exige un fichier local et vérifie le préfixe SHA256 officiel `f37072fd`.
Le SHA256 complet du fichier réellement chargé est consigné dans le run,
le rapport et les checkpoints. Le cache existant n'est pas écrasé, même
s'il est invalide : il faut alors choisir un autre répertoire et adapter
`encoder_weights` dans la configuration.

Inspection sans téléchargement :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -m src.ops.encoder_weights --cache-dir F:/Colorisation_COCO/torch-cache/hub/checkpoints
```

Téléchargement **uniquement si l'utilisateur exécute explicitement** :

```powershell
& .\.venv\Scripts\python.exe -m src.ops.encoder_weights --cache-dir F:/Colorisation_COCO/torch-cache/hub/checkpoints --download
```

La commande utilise désormais le `curl.exe` présent sous Windows et conserve
un fichier stable `resnet18-f37072fd.pth.part` dans le cache. Elle effectue
trois nouvelles tentatives au maximum après la première et reprend à partir
des octets reçus. Après interruption ou échec de vérification, le partiel est
conservé ; relancer exactement la même commande permet de reprendre.
`--retries 0` désactive les tentatives automatiques, sans désactiver la reprise.

Un verrou empêche deux transferts simultanés vers le même fichier. Le fichier
final n'est publié qu'après vérification du préfixe SHA256. Si le serveur
ignore une demande de reprise, le partiel n'est ni concaténé à une réponse
complète ni effacé. Ctrl+C arrête le processus curl lancé par ce script et
laisse le partiel disponible. Un cache final existant n'est jamais remplacé.
La commande ne réinstalle pas PyTorch ni torchvision.

### Incident de transfert tronqué et correction

La première tentative utilisateur a reçu environ 5,21 Mio sur les 44,7 Mio
annoncés, puis a échoué au contrôle SHA256. L'ancien transport torch.hub et
son nettoyage temporaire ne permettaient pas de reprendre cette tentative.
Il a été remplacé par le mécanisme décrit ci-dessus ; la vérification
d'intégrité reste obligatoire. Une connexion lente reste lente : la reprise
évite la perte de progression, sans garantir un débit supérieur.

Un contrôle HEAD uniquement sur le serveur officiel a confirmé
`Content-Length: 46830571` et `Accept-Ranges: bytes`, sans transfert des poids.
Des tests HTTP locaux avec fichiers de 32 Kio couvrent coupure, reprise à
l'octet, tentatives automatiques, serveur ignorant Range, mauvais hash et
cache final valide. Un test simule aussi Ctrl+C et vérifie l'arrêt du transfert.
Ces tests ne démontrent pas que la connexion distante restera stable.
Après correction du transfert : **83 tests réussis**, huit avertissements
connus, et Ruff réussi. Aucun téléchargement des vrais poids ni entraînement
COCO n'a été effectué par l'assistant pendant ce dépannage.

## Premier benchmark manuel, une époque

```powershell
& .\.venv\Scripts\python.exe -m src.models.train --config configs/unet_resnet18_frozen_benchmark.yaml
```

512 images train, 64 images du préfixe de validation, 128×128, batch 2,
une époque, encodeur gelé, L1 et Adam 0,0002 pour le décodeur.
Les meilleurs/derniers checkpoints et le rapport ont de nouveaux noms
`unet_resnet18_frozen_benchmark_*`. Une exécution ne les écrase pas.

Ce premier passage vérifie le fonctionnement et le coût. Il ne permet pas
de promettre une bonne colorisation après une seule époque. Arrêter les
serveurs inutiles avant ce calcul sur une machine à mémoire limitée.
Le benchmark doit être lancé par l'utilisateur ; aucun entraînement COCO
ou entraînement GPU long n'a été lancé pour préparer ce prototype.

Contrôle préparé : `configs/unet_resnet18_random_frozen_benchmark.yaml`.
Même architecture, même seed, mêmes images et mêmes paramètres du décodeur ;
seul `pretrained_encoder` est désactivé, avec des sorties différentes. L'encodeur
aléatoire est également gelé : c'est une ablation de l'apport des caractéristiques
préentraînées, pas une configuration recommandée pour le produit.

Les poids ImageNet constituent un préentraînement externe à comptabiliser ;
il ne faut pas présenter ce modèle comme ayant appris uniquement sur 512 images.

## Reprise, inférence et comparaison

Le checkpoint complet conserve tous les poids de l'encodeur et du décodeur.
`load_generator` et `--resume` ne relisent pas le cache ImageNet et ne
téléchargent rien. Le gel et l'architecture sont reconstitués depuis les
métadonnées ; leur changement en reprise est refusé.

Après le benchmark, l'évaluation commune pourra ajouter le nouveau modèle
sans retirer U-Net et Pix2Pix :

```powershell
$env:TORCH_HOME = 'F:\Colorisation_COCO\torch-cache'
& .\.venv\Scripts\python.exe -m src.models.compare_quality --candidate models/checkpoints/unet_resnet18_frozen_benchmark_best.pt --output reports/audit/resnet18_frozen_benchmark_validation64 --count 64 --gallery-count 8 --seed 42 --lpips-net squeeze
```

Le répertoire de sortie doit être nouveau. La galerie et les métriques
présentent gris, références, U-Net, Pix2Pix et candidat sur les mêmes images.
Les métriques LPIPS restent celles de SqueezeNet v0.1, sans mélange avec
AlexNet/VGG. La qualité sera jugée sur plusieurs scènes, sans gain artificiel
de saturation et sans réutiliser le test final pour régler les paramètres.

Le pipeline d'export ONNX sait reconstruire ce générateur depuis son checkpoint,
consigne `generator_arch` dans les métadonnées et teste cinq sondes de parité.
Le backend ONNX affiche une architecture distincte `unet/resnet18_unet`.
Aucun export de production ou changement de candidat Registry n'est fait ici.

## Vérifications réalisées sans téléchargement

- Normalisation comparée à la conversion Lab de référence, gradients finis
  y compris sur les pixels noirs.
- Shapes portrait/paysage, bornes tanh, apprentissage effectif du décodeur.
- Paramètres et BatchNorm gelés, comportement non gelé testé séparément.
- Chargement et provenance de poids de cache simulés, cache invalide refusé.
- Chargement d'un checkpoint complet sans son ancien cache.
- Entraînement synthétique continu versus repris, avec états finaux identiques.
- Export ONNX à poids aléatoires/synthétiques : cinq sondes et parité < 1e-4.
- Contrôle apparié de configuration et protection des sorties existantes.

Les tests utilisant des poids aléatoires/synthétiques valident le code ; ils
ne démontrent pas la qualité des représentations ImageNet ni de la colorisation.
Les poids ImageNet réels ne sont pas présents à la fin de cette préparation.

Bilan final : **76 tests réussis**, huit avertissements de conversion Lab,
PSNR exact-match et import multipart ; Ruff réussi sur `src backend tests scripts`.
Les 13 notebooks sont validés statiquement. L'export ONNX du prototype passe
après enregistrement de la moyenne et de l'écart-type ImageNet comme buffers
du modèle, sans les avertissements initiaux de constantes non référencées.

## Premier benchmark réel exécuté par l'utilisateur

Run `424c7be17be7496cb09c9d0e11914752`, FINISHED, une époque sur les
512/64 images prévues, CPU. Durée MLflow vérifiée : **23,109 secondes**.
Les poids ImageNet ont le SHA256 complet
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

| Mesure après une époque | Valeur |
|---|---:|
| Perte L1 d'entraînement moyenne | 0,2035 |
| MAE ab de validation | 0,16019 |
| PSNR | 16,34955 |
| SSIM | 0,53103 |
| DeltaE00 | 19,07703 |

Le fonctionnement est confirmé, mais les scores restent mauvais : le décodeur
initialisé aléatoirement n'a appris que pendant cette époque. On ne présente
pas ce benchmark comme une amélioration des modèles déjà entraînés sur COCO.
Une comparaison à l'encodeur aléatoire apparié reste nécessaire avant de
choisir une expérience plus longue.

Vérification directe du gel après l'exécution : les 100 tenseurs de l'encodeur
présents dans le fichier officiel sont identiques, bit à bit, dans le dernier
checkpoint ; les 20 compteurs BatchNorm absents de l'ancien fichier officiel
sont restés à zéro. Les paramètres et statistiques de l'encodeur n'ont donc
pas été modifiés par cette époque. L'initialisation et la configuration sont
conformes au protocole.

Les nombreux avertissements correspondent à des conversions Lab vers sRGB
avec clipping de valeurs hors gamut. Le calcul a terminé normalement ; ces
avertissements ne sont pas supprimés ni présentés comme une preuve de qualité.

Étape manuelle suivante : contrôle apparié, une époque, sans nouveau poids
externe ni remplacement des checkpoints précédents :

```powershell
& .\.venv\Scripts\python.exe -m src.models.train --config configs/unet_resnet18_random_frozen_benchmark.yaml
```

Ce contrôle a ensuite été exécuté par l'utilisateur ; résultat et diagnostic
ci-dessous. Aucun entraînement COCO n'a été lancé par l'assistant pour vérifier ces résultats.

## Contrôle aléatoire : résultat négatif du premier départ ImageNet

Run `2b61f0312f4e4e4ca953831bfc7821ea`, FINISHED, **22,369 secondes**.
Les paramètres MLflow et les SHA256 des manifestes sont identiques à ceux du
benchmark préentraîné, hors noms d'expérience/sorties et option de préentraînement.

| Après une époque, même préfixe de 64 images | ImageNet | Encodeur aléatoire gelé |
|---|---:|---:|
| MAE ab | 0,16019 | **0,12166** |
| DeltaE00 | 19,0770 | **16,7049** |
| PSNR | 16,34955 | **18,69855** |
| SSIM | 0,53103 | **0,66184** |

Le préentraînement n'apporte donc pas de bénéfice démontré après cette époque
dans cette configuration. Cela ne prouve pas une infériorité finale d'ImageNet
ou une supériorité générale des caractéristiques aléatoires.

### Diagnostic en mémoire, sans entraînement supplémentaire

Un diagnostic supplémentaire, conservé dans
`reports/audit/resnet18_normalization_probe.json`, vérifie :

- Les décodeurs initiaux, reconstruits avec seed 42, ont exactement les mêmes
  tenseurs malgré les encodeurs différents. Leur SHA256 est
  `7a720cf50ad5233f3e256b3cca62a711ce7e6544e46a161de946b6059f5216d3`.
- Avant toute mise à jour, leur MAE de validation en mode eval est déjà
  différente : **0,42845** avec ImageNet, **0,29805** avec l'encodeur aléatoire.
  Les activations des encodeurs conditionnent différemment la même tête aléatoire.
- Un recalibrage des seules statistiques BatchNorm du décodeur a été testé
  en mémoire sur les 512 images du train, sans augmentation ni optimiseur.
  Les paramètres et buffers de l'encodeur restent inchangés. La MAE devient
  **0,16026** pour ImageNet et **0,12147** pour l'aléatoire : cela n'explique
  pas l'écart observé.
- Les empreintes des checkpoints sur disque sont identiques avant et après.
  Le recalibrage n'est pas sauvegardé ni intégré automatiquement au pipeline.

Ce diagnostic s'appuie sur le comportement des statistiques d'évaluation de
[BatchNorm2d dans PyTorch 2.7](https://docs.pytorch.org/docs/2.7/generated/torch.nn.BatchNorm2d.html).
Il ne constitue pas une démonstration de la cause unique du résultat négatif.

### Ablation préparée : sortie initiale neutre

Une option `output_init: neutral` met seulement les poids et biais de la
convolution de sortie à zéro lors d'une nouvelle initialisation. La sortie
tanh initiale vaut donc ab=0, soit les niveaux de gris. Cette décision fournit
un point de départ connu ; elle ne résout pas la tâche de colorisation.
Après la première mise à jour, la tête peut produire des ab non nuls ; les
gradients atteignent ensuite les couches précédentes du décodeur.

Le défaut `output_init: default` conserve le comportement et les résultats
historiques. Le chargement d'un checkpoint n'efface jamais sa tête apprise :
les poids sérialisés remplacent l'initialisation du constructeur. La reprise
refuse de changer `output_init` pour éviter de mélanger les expériences.
L'option est consignée dans la configuration, les nouveaux rapports et les
métadonnées des checkpoints et exports.

Les deux nouvelles configurations conservent seed, encodeur gelé, décodeur,
optimiseur, sous-ensembles, batch, résolution et nombre d'époques. Seuls les
noms de sorties et `output_init` changent par rapport aux essais correspondants :

- `configs/unet_resnet18_neutral_frozen_benchmark.yaml` : encodeur ImageNet.
- `configs/unet_resnet18_random_neutral_frozen_benchmark.yaml` : contrôle aléatoire.

Vérification sans entraînement sur les 64 images du préfixe de validation :
ab initial strictement nul, MAE **0,07469**. C'est le score de la baseline
grise, pas un gain de colorisation. Preuve :
`reports/audit/resnet18_neutral_initialization_check.json`.
L'objectif après apprentissage reste de produire des couleurs plausibles,
évaluées par galerie et LPIPS, pas de préserver artificiellement une sortie grise.

Étape manuelle suivante, une époque et aucun poids externe supplémentaire :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -m src.models.train --config configs/unet_resnet18_neutral_frozen_benchmark.yaml
```

Cette nouvelle ablation n'a pas encore été entraînée sur COCO par l'assistant.
**84 tests réussis**, cinq avertissements connus, Ruff réussi après ajout
de l'option. Les tests vérifient le départ neutre, la possibilité d'apprendre
une chroma non nulle, le chargement de poids appris et la reprise déterministe.

## Résultat du départ neutre ImageNet

Run utilisateur `3f78da90b4014d8eb2877b8db0e99f2b`, FINISHED,
**22,654 secondes**, une époque. `output_init=neutral`, `pretrained_encoder=True`
et `freeze_encoder=True` vérifiés dans MLflow. Sur les 64 images de suivi du
préfixe : MAE **0,07018**, DeltaE00 **9,84006**, PSNR **23,51760**, SSIM **0,91782**.
Le départ neutre supprime le mauvais comportement initial observé avec la
tête aléatoire sur ce benchmark. Cela n'établit pas encore un avantage des
caractéristiques ImageNet ni une bonne colorisation après apprentissage long.

Évaluation figée exécutée par l'assistant sur le tirage commun de 64 images,
avec les deux baselines, huit scènes de galerie et LPIPS déjà en cache :

```powershell
$env:TORCH_HOME = 'F:\Colorisation_COCO\torch-cache'
& .\.venv\Scripts\python.exe -X utf8 -m src.models.compare_quality --candidate models/checkpoints/unet_resnet18_neutral_frozen_benchmark_best.pt --output reports/audit/resnet18_neutral_benchmark_validation64 --count 64 --gallery-count 8 --seed 42 --lpips-net squeeze
```

| Tirage commun de validation, 64 images | U-Net full de référence | ResNet18 neutre, époque 1 |
|---|---:|---:|
| MAE ab | 0,06938 | 0,07289 |
| DeltaE00 | 9,48613 | 9,90602 |
| SSIM | 0,91866 | 0,91178 |
| LPIPS-SqueezeNet v0.1 | **0,15791** | 0,17569 |
| Chroma moyen | 7,20459 | 5,29391 |
| Ratio chroma prédit/référence | 0,45075 | 0,33121 |

Les deux planches ont été inspectées : les couleurs ne sont plus complètement
neutres, mais restent faibles ; ciel, végétation, vêtements et oranges de la
référence sont encore mal retrouvés. Ce modèle n'est pas meilleur que l'U-Net
full sur cet échantillon et ne remplace ni son export ni l'alias Registry.
Les budgets d'apprentissage sont différents ; cette comparaison sert à situer
le candidat provisoire, pas à isoler l'effet du préentraînement.

Il reste à exécuter le contrôle apparié avec tête neutre et encodeur aléatoire,
une époque sur les mêmes 512/64 images :

```powershell
& .\.venv\Scripts\python.exe -m src.models.train --config configs/unet_resnet18_random_neutral_frozen_benchmark.yaml
```

Aucun téléchargement ni entraînement COCO supplémentaire n'a été effectué par
l'assistant pour cette vérification. Le contrôle aléatoire neutre a ensuite
été exécuté par l'utilisateur ; bilan ci-dessous.

## Contrôle neutre terminé et pilote de reconstruction

Run `25ffb82446c341b587d974d30571cf20`, FINISHED, **24,482 secondes**.
Les paramètres et empreintes des manifestes sont appariés au run ImageNet,
hors préentraînement et noms de sorties/expérience.

| Une époque, même préfixe de validation, tête neutre | ImageNet gelé | Aléatoire gelé |
|---|---:|---:|
| MAE ab | **0,07018** | 0,07274 |
| DeltaE00 | **9,84006** | 10,15489 |
| PSNR | **23,51760** | 23,27827 |
| SSIM | **0,91782** | 0,91687 |

L'avantage initial de MAE est d'environ **3,52 %** pour ImageNet dans cette
configuration à tête neutre. Une époque, une seed et 64 images de suivi ne
suffisent pas à conclure à une supériorité perceptuelle ou finale. Le diagnostic
précédent du candidat ImageNet reste valable : couleurs encore faibles,
LPIPS moins bon que l'U-Net full sur le tirage commun.

Les vérifications d'initialisation sont terminées. Un pilote de reconstruction
est préparé dans `configs/unet_resnet18_neutral_frozen_pilot.yaml` :
**8 192 images train, 512 images de suivi, cinq époques maximum, patience 3**,
L1 et Adam 0,0002, encodeur gelé, même résolution 128×128 et batch 2.
Ce nouveau run repart de l'encodeur ImageNet en cache et d'un décodeur neuf
avec tête neutre ; il ne reprend pas le benchmark de 512 images, car changer
les sous-ensembles en reprise est interdit. Ses sorties sont distinctes.

Estimation indicative : les benchmarks de 512 images ont pris 22,7 à 24,5
secondes ; une mise à l'échelle linéaire par 16 et cinq époques donne environ
30 à 33 minutes, hors effet du suivi de validation et variation de charge.
Prévoir prudemment **30 à 60 minutes**, sans garantie de durée. L'époque 1
permettra de remplacer cette estimation par une mesure.

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -m src.models.train --config configs/unet_resnet18_neutral_frozen_pilot.yaml
```

Le pilote n'est pas lancé par l'assistant. Les poids nécessaires sont déjà
en cache ; aucun téléchargement supplémentaire n'est prévu.
Le contrôle de même architecture est prêt dans
`configs/unet_resnet18_random_neutral_frozen_pilot.yaml` et pourra être exécuté
si le budget permet une comparaison plus longue. Ne pas présenter le contraste
ImageNet/aléatoire à une époque comme s'il avait été confirmé sur ce pilote.

Après le pilote, réévaluer best et last sur la sélection commune, avec LPIPS,
chroma et galeries. Une meilleure MAE ou une sortie proche du gris ne suffisent
pas : les couleurs doivent devenir plus plausibles et les artefacts ne pas
augmenter. Le candidat de l'application ne change pas avant ce contrôle.

## Résultat du pilote ImageNet neutre gelé — 26 novembre 2026

Run `5ade94b735b1493786c3fd4857adc183`, statut MLflow vérifié `FINISHED`,
durée totale **35,30 minutes**, cinq époques sur CPU, 8 192 images train et
512 images de suivi. Aucun nouvel entraînement n'a été lancé pour cette analyse.

| Époque | Perte train | MAE validation | DeltaE00 validation |
|---|---:|---:|---:|
| 1 | 0,07257 | 0,07033 | 9,83329 |
| 2 | 0,07091 | 0,06986 | 9,78680 |
| 3 | 0,06935 | 0,07027 | 10,10241 |
| 4 | 0,06850 | **0,06767** | **9,50627** |
| 5 | 0,06782 | 0,07011 | 10,00364 |

La dernière ligne de console décrit l'époque 5 ; le JSON rapporte le meilleur
checkpoint, époque 4. Les deux sont cohérents. La dégradation à l'époque 5
ne suffit pas à diagnostiquer un surapprentissage établi.

### Comparaison sur le tirage commun de 64 images

Deux évaluations terminées avec `src.models.compare_quality`, seed 42,
64 images, huit images de galerie, LPIPS-SqueezeNet v0.1. Les deux sélections
ont le SHA256 `876c1c2f3ea06e57aa08b6ee7e3b01d30aa41991b9d4dcfa8a7cb02611b9e322`.
Elles diffèrent des 512 images de suivi : ne pas mélanger ces scores.

| Mesure | U-Net full actuel | ResNet18 pilote best (4) | ResNet18 pilote last (5) |
|---|---:|---:|---:|
| PSNR ↑ | 23,84131 | **24,41727** | 23,96978 |
| SSIM ↑ | **0,91866** | 0,91398 | 0,91283 |
| DeltaE00 ↓ | 9,48613 | **9,02576** | 9,48283 |
| MAE ab ↓ | 0,06938 | **0,06533** | 0,06784 |
| LPIPS-SqueezeNet ↓ | 0,15791 | **0,14391** | 0,14907 |
| Chroma moyen prédit | 7,20459 | 9,70721 | 10,00383 |
| Rapport chroma / référence | 0,45075 | 0,60733 | 0,62588 |

Chroma de référence commun : 15,98350. Le best améliore MAE d'environ 5,8 %
et LPIPS de 8,9 % par rapport à l'U-Net actuel sur ce seul échantillon.
Le SSIM reste inférieur. Le contrôle random de cinq époques n'a pas été
exécuté : cette comparaison ne mesure pas isolément l'effet du préentraînement.
Les budgets d'apprentissage de l'ancien U-Net et du pilote diffèrent.

Les deux pages de galerie best ont été inspectées : ciel plus bleu sur les
deux vues urbaines, fruits plus jaunes/orangés et peau davantage colorée.
Les couleurs restent faibles ou beige/brun sur plusieurs scènes ; la chemise,
le collier rouge du chien, le distributeur rouge et certaines façades ne
retrouvent pas les couleurs de référence. Aucune note humaine n'est inventée
dans `visual_review.csv`. Ces observations sur huit images ne prouvent pas
une qualité générale ni un bon rendu des photographies argentiques hors COCO.

Rapports et galeries générés :

- `reports/audit/resnet18_neutral_pilot_best_validation64/summary.json`
- `reports/audit/resnet18_neutral_pilot_best_validation64/gallery_01.png`
- `reports/audit/resnet18_neutral_pilot_best_validation64/gallery_02.png`
- `reports/audit/resnet18_neutral_pilot_last_validation64/summary.json`

Commandes exécutées depuis la racine du projet, poids LPIPS déjà en cache :

```powershell
$env:TORCH_HOME = 'F:\Colorisation_COCO\torch-cache'
& .\.venv\Scripts\python.exe -X utf8 -m src.models.compare_quality --candidate models/checkpoints/unet_resnet18_neutral_frozen_pilot_best.pt --output reports/audit/resnet18_neutral_pilot_best_validation64 --count 64 --gallery-count 8 --seed 42 --lpips-net squeeze
& .\.venv\Scripts\python.exe -X utf8 -m src.models.compare_quality --candidate models/checkpoints/unet_resnet18_neutral_frozen_pilot_last.pt --output reports/audit/resnet18_neutral_pilot_last_validation64 --count 64 --gallery-count 8 --seed 42 --lpips-net squeeze
```

Le statut, la durée et les cinq points par métrique ont aussi été lus avec
`sqlite3`, connexion `file:mlflow.db?mode=ro`. Les deux évaluations se terminent
avec le code 0. Avertissements des anciennes options `pretrained` de LPIPS et
de conversion Lab hors gamut (valeurs écrêtées) ; aucun téléchargement observé.
Seule cette documentation est modifiée ; aucune modification de code, de poids
ou de configuration du service. Vérification documentaire : `git diff --check`.

Suite proposée : regarder les deux galeries, puis confirmer le gain sur une
sélection de validation plus large avant d'engager le budget du full COCO.
Conserver l'époque 4 comme candidat de ce pilote ; ne pas prolonger aveuglément
ni remplacer automatiquement le modèle de l'application. Le test officiel
de 5 000 images reste réservé à l'évaluation finale.
