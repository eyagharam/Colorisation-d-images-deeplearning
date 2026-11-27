# Recette et finalisation de livraison

## État final vérifié : Docker opérationnel

Le 27 novembre 2026 à 14:34 heure de Paris, la suite automatique est terminée
(`automated_delivery_finished`). Backend et frontend tournent sous Docker ;
le backend est `healthy`. L'interface est sur `http://localhost:3000`, Swagger
sur `http://127.0.0.1:8000/docs`, MLflow avec l'historique Windows sur
`http://127.0.0.1:5002`.

Les trois images Linux amd64 sont construites. Onze contrôles Chrome ont
également réussi contre Docker : même modèle sélectionné, quatre endpoints,
erreurs d'upload, galerie, fichier local, comparateur, variantes latentes et
PNG téléchargé. La webcam physique et l'acceptation visuelle restent manuelles.

Preuves finales :

- [Recette HTTP Docker](evidence/recette_docker_20261127.json).
- [Recette navigateur Docker](evidence/recette_docker_navigateur_20261127.json).
- [Capture Docker](evidence/recette_docker_application_20261127.png).
- [Identifiants des trois images et test MLflow isolé](evidence/docker_images_20261127.json).
- [Versions effectives du backend Linux](evidence/docker_backend_packages_20261127.txt).

L'image MLflow a réussi trois contrôles supplémentaires : santé, création
d'une expérience et création/lecture d'un nom de modèle dans le Registry.
Cette base de test était isolée, sans montage des données Windows ; son
conteneur temporaire a été arrêté et supprimé après contrôle. Il ne s'agit
pas d'un import de l'historique Windows ni d'une validation supplémentaire
des poids de colorisation.

Une première construction frontend avait échoué sur le DNS du CDN Docker.
Ses journaux ont été archivés avant reprise. Les builds backend/frontend ont
été réutilisés, puis MLflow et la recette complète ont réussi. Aucune
configuration DNS système n'a été modifiée.

## Contrôles effectivement terminés

Le 27 novembre 2026 à 13:06 heure de Paris, la recette a utilisé le frontend
React de production servi localement et une véritable API Uvicorn avec
`reviewed_selected_20261127/colorizer.onnx`, version
`unet-coco128-epoch4-bc04ae52`. La CVAE optionnelle était chargée, latent 8D.

**Onze contrôles réussis** par `node scripts/browser_smoke.mjs` :

1. Santé et identité du modèle sélectionné.
2. Inférence JSON et PNG encodé.
3. Inférence PNG directe, dimensions et header de latence.
4. Fichiers invalides et borne du paramètre latent rejetés.
5. Différence réelle des PNG entre deux vecteurs latents.
6. Exemple chargé et colorisé depuis React.
7. Curseur avant/après déplacé dans le navigateur.
8. Fichier local sélectionné via le véritable champ d'upload et colorisé.
9. Contrôle de variantes activé et inférence déclenchée depuis React.
10. Lien PNG valide, type et dimensions vérifiés : 420×270 sur cet exemple.
11. Latences serveur et client affichées.

Preuve JSON : [recette_locale_20261127.json](evidence/recette_locale_20261127.json).
Capture réellement produite :
[recette_application_20261127.png](evidence/recette_application_20261127.png).
Chrome installé a été lancé en headless avec un profil temporaire indépendant.
Aucun navigateur ni modèle supplémentaire n'a été téléchargé. Les exemples
sont des fixtures procédurales de test : ils ne prouvent pas la qualité sur COCO.
La webcam physique n'a pas été activée et reste à vérifier par l'utilisateur.

Rejouer cette recette exige des services déjà démarrés sur 8000 et 3000 et
l'export sélectionné avec ses métadonnées. La sortie est conservée dans un
nouveau dossier `reports/audit/browser_recipe_*`. Le script ferme uniquement
le navigateur qu'il vient de lancer.

## Suite automatique préparée

`scripts/finalize_delivery.py` attend la fin de l'évaluation revue, donc aussi
les opérations DVC différées derrière la sauvegarde dataset existante.
Il ne réentraîne pas et ne publie rien sur GitHub. Il effectue ensuite :

- Une nouvelle sauvegarde MLflow cohérente dans une destination F: distincte,
  incluant le run d'évaluation filtrée créé après la première sauvegarde.
- L'arrêt des seuls services de cette recette, après vérification du PID et
  de leur commande ; un PID réutilisé pour une autre application est conservé.
- La recette Docker avec l'export sélectionné et la CVAE optionnelle, si le
  moteur et la RAM le permettent. Aucun autre serveur utilisateur n'est arrêté.
- Le contrôle de la version servie et la régénération du rapport PDF.

Suivi : `python scripts/status_project.py`, rubrique `delivery`.
`automated_delivery_finished` prouve que la recette Docker a réussi ;
`needs_docker_resources` signale une limitation réelle à résoudre ;
`failed` contient l'erreur à examiner. La dernière phase ne valide jamais
automatiquement la webcam physique ni la qualité visuelle aux yeux de l'utilisateur.

Le mode Docker standard demande 2 300 Mio de RAM disponible. Après vérification
de WSL et fin des calculs, `--low-memory-docker` autorise une tentative avec
1 200 Mio de RAM et 2 048 Mio de swap libre. Les builds backend, frontend puis
MLflow sont séquentiels. Ce mode ne modifie aucun réglage Windows/WSL.

Le premier superviseur peut encore indiquer qu'une revue de doublons est
nécessaire : il décrit le protocole initial. La nouvelle évaluation utilise
les manifestes filtrés et conserve cette provenance au lieu de réécrire l'historique.

## Commandes de démonstration après les calculs

Les chemins sont relatifs à la racine `colorisation_coco`, pas au dossier parent.
Sans Docker, ouvrir deux terminaux à cette racine. Premier terminal :

```powershell
.\scripts\start_local.ps1 -Service api -Variants
```

Second terminal :

```powershell
.\scripts\start_local.ps1 -Service frontend
```

Le lanceur retrouve lui-même la racine et garde chaque service au premier plan.
Arrêter avec Ctrl+C dans son terminal. Les variantes sont optionnelles :
omettre `-Variants` pour ne charger que le modèle principal et économiser la RAM.

Pour Docker, restaurer d'abord les artefacts DVC, puis :

```powershell
$env:COLORIZER_EXPORT = 'reviewed_selected_20261127'
$env:LATENT_MODEL_PATH = '/app/models/export/latent_resnet18_pilot/colorizer.onnx'
docker compose up --build -d --wait
```

Vérifier `http://127.0.0.1:8000/health`, puis ouvrir
`http://localhost:3000` et `http://127.0.0.1:8000/docs`.
Si un serveur local occupe déjà un port, l'identifier avant de l'arrêter.
La présence des Dockerfiles et la validité Compose ne prouvent pas un build
ou un runtime réussi : consulter le JSON de recette Docker réel.

Après revue finale, un push Git demande encore la validation de l'utilisateur.
Les données et poids binaires restent dans DVC ; seuls code, documentation,
preuves légères et pointeurs `.dvc` doivent entrer dans Git.
