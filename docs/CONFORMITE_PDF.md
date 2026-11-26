# Suivi des exigences des PDF — 26 novembre 2026

## Documents effectivement lus

Les deux fichiers ont été retrouvés sur le Bureau et lus intégralement le
26 novembre 2026. Ils ne sont pas copiés dans Git.

- `C:/Users/pc/Desktop/Guide_Projet_Deep_Learning_Avance(1).pdf` :
  guide du professeur, 11 pages, année 2026–2027.
  SHA256 : `fd0e4457f45c40990ae01ce2cd8fca414e6327ef228b8f1f989a4f08bc11e092`.
- `C:/Users/pc/Desktop/Compte_rendu_Colorisation_Images_Jihed_Zouaghi_Gharam_Eya.pdf` :
  cadrage du sujet, 5 pages, daté du 13 octobre 2026 ; le document indique
  lui-même que le sujet est proposé pour validation par l'enseignant.
  SHA256 : `520af7608708376ce96c2f269975ca8cb8f3a06125b48918bef314707b222873`.

Le compte rendu précise le cas d'usage COCO/U-Net/Pix2Pix ; le guide fixe les
exigences transversales et celles de l'axe génératif. La présence du compte
rendu ne prouve pas une validation ultérieure par l'enseignant.

## État et actions à terminer

| Exigence et source | Preuves actuelles | Travail restant |
|---|---|---|
| Paires supervisées Lab, U-Net puis Pix2Pix (cadrage p. 2–4) | Modules `src`, configurations, dix époques sur 106 458 images par famille, comparaison complète sur 11 829 images internes | Améliorer le rendu désaturé ; ne pas présenter les pilotes comme le résultat final |
| Comparaison scientifique (guide p. 10, cadrage p. 2 et 4) | PSNR, SSIM, DeltaE00 et MAE ; U-Net meilleur sur ces mesures | L'objectif d'amélioration par Pix2Pix n'est pas atteint sur ces mesures ; le rapport doit conserver ce résultat négatif |
| LPIPS et métriques génératives (guide p. 3, cadrage p. 4) | Options LPIPS/FID implémentées dans `evaluate.py` | Installer les dépendances et poids après estimation du téléchargement ; mesurer les deux modèles selon le même protocole |
| Stabilisation GAN (guide p. 3) | Spectral normalization disponible, configuration d'ablation existante ; configuration full sans cette option | Une expérience smoke ne démontre pas son effet sur COCO complet ; prévoir une ablation comparable et budgétée |
| Interpolation latente interactive (guide p. 3) | Absente du générateur déterministe actuel | Concevoir une extension avec un latent effectivement appris, ou faire valider une adaptation par l'enseignant ; un curseur de saturation ou avant/après n'est pas une interpolation latente |
| Données sans fuite et contrôle des doublons (guide p. 11, cadrage p. 3) | Manifestes disjoints, splits reproductibles, audit de décodage complet sans image invalide | Vérifier les doublons de contenu et images proches entre partitions ; identifier le PNG du train sans modifier les originaux |
| Endpoints FastAPI, Pydantic, Swagger et erreurs HTTP (guide p. 6) | Quatre endpoints présents ; véritable ONNX chargé, Swagger accessible, image invalide rejetée en 400 | Renforcer la précision des schémas et les cas limites d'upload ; tests HTTP effectués avec TestClient, démo navigateur à terminer |
| UX upload, galerie, webcam (guide p. 6) | Interface React et comparaison avant/après présentes, build validé ; cadrage et dimensions préservés, tests portrait/paysage avec ONNX réel | Démonstration manuelle webcam/galerie/upload et comparateur dans un navigateur |
| Latences client et serveur (guide p. 6 et 10) | Durée client jusqu'à réception du PNG, durée serveur du seul appel ONNX ; header exposé par CORS | Vérification visuelle dans le navigateur ; les deux mesures couvrent des périmètres différents |
| Versioning DVC des données et checkpoints (guide p. 6 et 11) | Métadonnées `.dvc` des deux dossiers COCO ; cache local sur F: | Ajouter checkpoints et export retenus à DVC ; définir une sauvegarde ; aligner le pipeline sur les configurations utilisées |
| Tracking et Registry (guide p. 6) | Runs et artefacts MLflow locaux | Registry vide lors du diagnostic : enregistrer le candidat, documenter sa version et sa promotion |
| ONNX Runtime (guide p. 6) | Export U-Net epoch 7, cinq sondes de parité, chargement réel API validé | Démonstration avec les artefacts sauvegardés par DVC |
| Dockerfiles multi-stage et Compose (guide p. 7) | Frontend multi-stage, fichiers Compose et backend présents | Backend encore en une étape ; ancien chemin du modèle dans Compose ; moteur Docker local indisponible lors du diagnostic |
| CI lint, tests, build conteneurs (guide p. 7) | Workflows présents ; anciens workflows réussis | Contrôler les workflows de chaque nouvelle livraison, couvrir les chemins d'inférence pertinents |
| Ressources et latence (cadrage p. 2 et 4) | Latence ONNX et taille des artefacts mesurées | Mesure mémoire selon un protocole documenté |
| Rapport LaTeX/PDF et démo sans slides (guide p. 7, 10–11) | Bilans Markdown intermédiaires | Rapport technique LaTeX compilé en PDF, analyse critique et répétition de la démo de 15–20 minutes ; aucun diaporama demandé |

Les scores de classe et les boîtes de détection du guide sont à contextualiser
pour la colorisation : ne pas fabriquer de probabilités de classes pour ce
modèle. Le cadrage prévoit une comparaison visuelle avant/après.

## Ordre de poursuite

1. Terminer la validation manuelle API/React avec le véritable export ; la
   géométrie de sortie est corrigée, voir `RENDU_IMAGE_ENTIERE.md`.
2. Sauvegarder les checkpoints et l'export via DVC, puis rendre le Registry
   et Compose cohérents avec ce candidat.
3. Fixer le protocole perceptuel et le budget LPIPS/FID, étudier l'extension
   latente et la stabilisation avant tout nouvel entraînement long.
4. Finaliser la sélection sur validation, puis évaluer sur le test réservé
   de 5 000 images sans le réutiliser pour régler les hyperparamètres.
5. Compiler le rapport et répéter la démonstration technique.

Le guide p. 7 précise que `dvc.yaml` est optionnel. Le versioning effectif
des données et des checkpoints reste obligatoire ; un `dvc.lock` absent
ne constitue donc pas, à lui seul, une non-conformité.
