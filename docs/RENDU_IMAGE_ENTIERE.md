# Inférence avec conservation de l'image entière — 26 novembre 2026

## Correction

Le backend recadrait l'entrée au centre avec `ImageOps.fit` et renvoyait un
PNG carré à la résolution du modèle. Une partie des photos rectangulaires
était perdue et la luminosité était reconstruite en basse résolution.

Désormais, l'orientation EXIF est appliquée, puis l'image entière est
convertie en niveaux de gris. Une copie réduite en carré est fournie au modèle
ONNX existant. Les deux plans chromatiques prédits sont agrandis par
interpolation bilinéaire en flottants ; ils sont combinés au canal Lab L de
l'image en niveaux de gris à sa résolution d'origine. La conversion finale
Lab vers RGB est effectuée par bandes de 256 lignes pour limiter les
allocations temporaires. Le canal L de référence est conservé avant conversion
RGB ; le clipping des couleurs hors gamut et l'arrondi en PNG 8 bits peuvent
modifier légèrement la luminosité finale.

Le PNG respecte les dimensions après orientation EXIF. `/predict` annonce
les dimensions réelles de ce PNG, tandis que `image_size` dans les métadonnées
reste la taille d'entrée du réseau. `/predict/visualize` conserve son format
PNG et son header de latence ONNX. React utilise `object-fit: contain` sur
les deux images du comparateur, avec des marges si nécessaire, et conserve
leur alignement. Les miniatures de la galerie ne sont pas concernées.

Une limite de 8 000 000 pixels décodés est vérifiée avant le décodage complet,
en plus de la limite existante de 10 Mo pour l'upload. Au-delà, HTTP 400
demande de réduire l'image ; aucune réduction silencieuse n'est appliquée.
Cette limite borne la charge par requête, sans garantir l'absence de pression
mémoire lorsque plusieurs requêtes s'exécutent simultanément.

## Vérifications exécutées

```powershell
.\.venv\Scripts\python.exe -m ruff check src backend tests scripts
.\.venv\Scripts\python.exe -m pytest -q backend/tests
.\.venv\Scripts\python.exe -m pytest -q tests backend/tests
```

Depuis `frontend` :

```powershell
npm.cmd run build
```

- Ruff réussi ; **50 tests réussis**, cinq avertissements existants.
- Tests ciblés : portrait, paysage, carré, image d'un pixel de large,
  détails fins de luminance avec chroma neutre, conservation des bords dans
  l'entrée réseau, absence d'utilisation de la chroma source, orientation
  EXIF, agrandissement des plans chromatiques et contrôle du nombre de pixels.
- Le test HTTP vérifie que les dimensions JSON correspondent à celles du
  PNG et non à la résolution fixe du modèle.
- Compilation React réussie en 3,53 secondes.
- Véritable ONNX `unet-coco128-epoch7-4d38857f` testé par TestClient sur deux
  images du manifeste **train**, fournies en niveaux de gris :

| Orientation | Entrée | PNG de sortie | HTTP |
|---|---|---|---|
| Paysage | 640×480 | 640×480 | 200 |
| Portrait | 478×640 | 478×640 | 200 |

Les endpoints JSON et PNG ont été vérifiés ; un faux PNG est rejeté en 400.
La galerie et la preuve JSON sont conservées localement dans
`reports/audit/geometry_mpl7l2fd/` (exclu de Git). Inspection visuelle de
`comparison.png` : scène entière et détails conservés, couleurs encore faibles.
La validation dans un vrai navigateur reste manuelle ; la compilation seule
ne valide pas le glissement du comparateur ou la webcam.

## Portée scientifique

Les poids ONNX et PyTorch, l'architecture, l'entraînement et les manifestes
ne sont pas modifiés. Aucun entraînement ni test final COCO n'a été lancé.
La réduction carrée temporaire déforme les proportions de l'entrée réseau ;
la remise à la taille originale inverse cette géométrie pour les couleurs,
sans transformer cette opération en inférence haute résolution du réseau.
La précision spatiale des couleurs reste limitée par sa résolution 128×128.

Le pipeline d'évaluation scientifique conserve son prétraitement géométrique
fixe : les scores de validation attachés au modèle décrivent ce protocole,
pas une nouvelle évaluation du rendu pleine image. Les chiffres historiques
ne doivent pas être présentés comme des mesures de ce nouveau parcours web.
La désaturation du candidat reste un problème de modélisation à traiter.

## Essai manuel

Redémarrer l'API et utiliser le véritable modèle avec les commandes de
`REPRISE_API_2026-11-26.md`, puis ouvrir React. Tester une photo paysage et
une photo portrait, déplacer le curseur, télécharger les PNG et vérifier leurs
dimensions. Les marges du comparateur sont normales et permettent de montrer
l'image entière. Pour une photo dépassant 8 millions de pixels, préparer une
copie réduite en conservant le fichier original.
