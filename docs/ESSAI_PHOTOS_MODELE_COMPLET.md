# Essai réel des modèles ONNX — 27 novembre 2026

Les deux photographies précédemment fournies ont été traitées avec les vrais
exports locaux, via `ONNXColorizer`, sans entraîner de modèle supplémentaire.
Les originaux du Bureau sont conservés. Les sorties sont sous
`reports/audit/photo_preview_full_20261127` ; `manifest.json` enregistre les
empreintes des entrées, versions, dimensions et latences du seul appel ONNX.
Les mesures de cette prévisualisation ont été faites pendant la réévaluation
et ne remplacent pas un benchmark isolé.

## Sorties inspectées

- `dyrholaey_resnet18_full.png` : ciel légèrement bleu, eau peu colorée,
  texture de la falaise préservée. Les teintes restent faibles.
- `ilforddelta100080225-4_resnet18_full.png` : ciel bleu-gris, route et détails
  préservés, champ presque gris. Le résultat ne permet pas de revendiquer
  une colorisation professionnelle générale.
- Variantes CVAE de Dyrholaey, alpha 0 et 1 : la teinte de l'eau et des rochers
  varie entre brun/olive et gris/bleu. Il s'agit d'une variation du latent
  appris, pas d'une preuve de restitution des couleurs historiques.

Il n'existe pas de référence couleur pour ces entrées : aucun score de
fidélité PSNR/LPIPS/DeltaE n'est inventé. Les contrôles quantitatifs COCO
utilisent séparément les mêmes images de référence pour chaque modèle.

Commande de reproduction, choisir un nouveau dossier de sortie :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -X utf8 scripts/preview_photos.py --images 'C:/Users/pc/Desktop/ilforddelta100080225-4.jpg' 'C:/Users/pc/Desktop/dyrholaey.jpg' --output reports/audit/photo_preview_new
```

Le script refuse un dossier existant. Un premier essai avait révélé l'absence
de la racine du projet dans le chemin d'import ; ce point a été corrigé et
la commande réelle s'est terminée avec dix PNG aux dimensions attendues.

## Recette navigateur à effectuer après les calculs

Le modèle ci-dessous est le candidat full actuel. La réévaluation filtrée
doit encore confirmer la sélection ; son export final aura un autre dossier.
Ces commandes de démonstration ne modifient pas les alias du Registry.

Dans un terminal API à la racine du projet, après vérification que le port
8000 est libre :

```powershell
$env:MODEL_PATH = 'models/export/unet_resnet18_coco128_epoch4/colorizer.onnx'
$env:LATENT_MODEL_PATH = 'models/export/latent_resnet18_pilot/colorizer.onnx'
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Contrôler `http://127.0.0.1:8000/health` et `/docs`. Un 404 à la racine `/`
n'indique pas une panne : aucun endpoint racine n'est défini.

Dans un second terminal, placé dans `frontend` : `npm.cmd run dev`.
Ouvrir l'URL locale affichée par Vite. Vérifier l'upload des deux photos,
le comparateur sur tout le cadrage, les latences et le téléchargement PNG.
Les variantes apparaissent uniquement si le modèle latent est chargé.
Tester la webcam uniquement après autorisation du navigateur.

Ne pas arrêter un processus utilisateur pour libérer un port sans avoir
identifié son rôle. Sur cette machine de 8 Go, éviter de cumuler la recette
navigateur et les calculs lourds de réévaluation.
