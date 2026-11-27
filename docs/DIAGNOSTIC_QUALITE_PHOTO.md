# Cas réel : dominante sépia de l'U-Net — 26 novembre 2026

## Vérification sur les fichiers fournis

Entrée utilisateur : `C:/Users/pc/Desktop/ilforddelta100080225-4.jpg`.
Sortie utilisateur : `C:/Users/pc/Downloads/colorized.png`.
Ces images personnelles restent hors Git ; les preuves calculées sont dans
`reports/audit/quality_photo_uggicxc2/`, également exclu de Git.

- Dimensions d'entrée et de sortie : 1186×1200, cadrage conservé.
- Reproduction avec le backend et l'ONNX U-Net actuel : écart maximal
  **0 niveau sur 255**, sur tous les canaux et pixels du PNG fourni.
- Prédictions PyTorch versus ONNX sur cette même entrée réseau : écart
  maximal **1,006e-7** en ab normalisé.
- L'export et le rendu applicatif reproduisent donc le défaut du modèle.
  L'hypothèse d'une dominante ajoutée uniquement par React/API est écartée
  pour ce cas précis.

Le générateur possède 1 042 866 paramètres, cinq descentes U-Net et 16 canaux
de base ; il a été entraîné sans encodeur préentraîné, à 128×128. Les modèles
ont parcouru les 106 458 images train pendant dix époques chacun ; le meilleur
checkpoint est l'époque 7 selon la MAE ab sur 512 images internes. La taille
du dataset ne garantit pas une colorisation perceptuellement satisfaisante.

## Comparaison avec le Pix2Pix déjà entraîné

Les deux checkpoints ont été appliqués à la même entrée, sans nouvel
entraînement, avec reconstruction à la taille originale et sans gain de
saturation. La galerie `comparison.png` a été inspectée.

| Mesure descriptive de sortie | U-Net | Pix2Pix |
|---|---:|---:|
| Chroma C* moyen | 7,939 | 9,060 |
| Pixels C* < 5 (%) | 26,725 | 20,840 |
| a* moyen | 2,160 | 0,946 |
| b* moyen | 7,529 | -1,055 |

U-Net produit une dominante brun-jaune sur le ciel et le terrain. Pix2Pix
propose ici un ciel bleuté et des variations de teinte plus marquées, avec
encore des taches et des couleurs incertaines. Davantage de chroma n'est
pas une preuve de qualité. L'original en noir et blanc n'a pas de référence
couleur : aucune PSNR, SSIM, LPIPS ou DeltaE de justesse des couleurs n'est
déduite de cette photo.

Cette observation ne remplace pas la comparaison complète : U-Net reste
meilleur sur les quatre métriques pixel/colorimétriques déjà mesurées sur
la validation interne. Le jugement perceptuel et ces moyennes ne sont pas
interchangeables. Le candidat Registry n'est pas changé sur la base d'une
seule photo.

## Export pour essai utilisateur

Le Pix2Pix existant a été exporté dans un nouveau dossier :
`models/export/pix2pix_coco128_epoch7/colorizer.onnx`, avec ses métadonnées.

```powershell
.\.venv\Scripts\python.exe -m src.models.export_onnx --checkpoint models/checkpoints/pix2pix_coco128_full_best.pt --output models/export/pix2pix_coco128_epoch7/colorizer.onnx --validation-report reports/metrics/pix2pix_coco128_full_validation_complete.json
```

Version : `pix2pix-coco128-epoch7-fc4e502d`. Les cinq sondes de parité passent,
écart maximal **2,369e-6**. Le premier exporteur a rencontré une erreur
d'encodage Unicode de console ; le fallback legacy existant a réussi et
les contrôles de parité ont validé son résultat. Les avertissements sur
torchvision concernent des opérateurs non utilisés par ce générateur.

L'API a été vérifiée en processus isolé avec ce nouvel export : modèle prêt,
métadonnées Pix2Pix, PNG HTTP 200 et dimensions 1186×1200. Résultat :
`reports/audit/quality_photo_uggicxc2/pix2pix_onnx.png`.
Le serveur utilisateur et l'alias Registry ne sont pas modifiés par ce test.
L'export d'essai reste local et n'est pas encore ajouté à DVC.

Dans le terminal FastAPI, arrêter le serveur actuel avec Ctrl+C, puis :

```powershell
$env:MODEL_PATH = 'models/export/pix2pix_coco128_epoch7/colorizer.onnx'
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Recharger React et coloriser les mêmes photos pour comparer. Retour U-Net :
utiliser `models/export/unet_coco128_epoch7/colorizer.onnx` comme MODEL_PATH
et redémarrer FastAPI.

## Priorité scientifique avant Docker

1. Comparer les deux modèles sur un ensemble fixé de scènes de validation,
   comprenant ciel/végétation, personnes et objets ; conserver les échecs.
   Les photos personnelles sont des illustrations externes, pas le test COCO.
2. Préparer LPIPS/FID avec un budget explicite de téléchargement et de calcul,
   puis compléter la sélection par une analyse visuelle reproductible.
3. Si les modèles restent insatisfaisants, préparer une expérience de
   modélisation ciblée, en préservant les baselines : capacités sémantiques,
   objectif perceptuel et stabilisation GAN sont des pistes à tester,
   pas des corrections garanties. L'ablation L1 pondérée déjà négative ne
   doit pas être présentée comme une solution acquise.
4. Obtenir l'accord avant téléchargement important ou entraînement long.
   Ne pas simplement multiplier les époques ou la saturation pour masquer
   le problème, ni modifier la sélection sur le test réservé.

Références primaires consultées :
[Zhang, Isola et Efros, Colorful Image Colorization](https://arxiv.org/abs/1603.08511)
présente une classification des couleurs avec rééquilibrage pour traiter
la diversité des sorties ; notre L1 pondérée n'en est pas une reproduction.
[Isola et al., Pix2Pix](https://phillipi.github.io/pix2pix/) étudie la traduction
conditionnelle et l'effet de l'objectif. Ces travaux motivent les expériences,
sans démontrer la cause unique ni garantir la réussite sur cette photo.
