# Suivi des exigences des PDF — actualisé le 27 novembre 2026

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
| LPIPS et métriques génératives (guide p. 3, cadrage p. 4) | Comparaison filtrée commune sur 512 images, trois tests sur 4 997 images et FID/IS filtrés sur 2 048 images terminés ; voir `RESULTATS_FILTRES_2026-11-27.md` | Conserver les protocoles distincts ; limites de petit effectif FID et de graine unique au rapport |
| Stabilisation GAN (guide p. 3) | Ablation pilote appariée terminée, une graine ; normalisation spectrale : MAE −5,33 %, LPIPS −4,68 % sur le tirage historique | Portée limitée au pilote ; pas de preuve de stabilité générale ni de résultat full avec cette option ; voir `BILAN_ABLATIONS_2026-11-27.md` |
| Interpolation latente interactive (guide p. 3) | CVAE résiduelle entraînée sur 8 192 images ; variation des sorties et parité ONNX mesurées ; interpolation API et interface conditionnelle disponibles | Recette navigateur et jugement humain ; diversité apprise ne signifie pas justesse sémantique |
| Données sans fuite et contrôle des doublons (guide p. 11, cadrage p. 3) | Audit complet terminé ; revue visuelle par l'assistant, neuf paires retenues et un faux positif ; train inchangé, validation filtrée 11 823, test filtré 4 997 | Revue humaine du protocole ; filtrage a posteriori documenté, recherche dHash non exhaustive ; ne pas qualifier les anciens scores de scores sans fuite |
| Endpoints FastAPI, Pydantic, Swagger et erreurs HTTP (guide p. 6) | Quatre endpoints présents ; véritable ONNX chargé, Swagger accessible, image invalide rejetée en 400 | Renforcer la précision des schémas et les cas limites d'upload ; tests HTTP effectués avec TestClient, démo navigateur à terminer |
| UX upload, galerie, webcam (guide p. 6) | Build, upload, galerie, comparateur et PNG testés dans Chrome headless avec la vraie API ; preuves sous `docs/evidence` | Webcam physique et acceptation visuelle humaine restent à vérifier |
| Latences client et serveur (guide p. 6 et 10) | Durée client jusqu'à réception du PNG, durée serveur du seul appel ONNX ; header exposé par CORS | Vérification visuelle dans le navigateur ; les deux mesures couvrent des périmètres différents |
| Versioning DVC des données et checkpoints (guide p. 6 et 11) | Sauvegardes modèles et datasets terminées ; manifestes filtrés et nouvel export ajoutés à DVC et poussés vers la sauvegarde locale F: | Prévoir une copie hors site ; F: reste sur le même ordinateur |
| Tracking et Registry (guide p. 6) | Runs et candidats enregistrés ; sélection figée avant test ; run filtré `149112e442bb4d7b9760e7db137684a6` terminé et inclus dans une nouvelle sauvegarde cohérente | Aucune promotion d'alias de production revendiquée ; la démonstration doit distinguer candidat Registry et déploiement local |
| ONNX Runtime (guide p. 6) | Nouvel export lié à la validation par SHA256, parité maximale 3,58e-7 ; version ResNet18 époque 4 vérifiée par HTTP et navigateur | Compose est aligné sur cet export par défaut ; le runtime Docker doit encore être validé |
| Dockerfiles multi-stage et Compose (guide p. 7) | Backend/frontend multi-stage, montage du modèle, santé, non-root et Compose valide ; image MLflow séparée | Moteur arrêté au diagnostic ; builds/recette programmés après les calculs si RAM suffisante |
| CI lint, tests, build conteneurs (guide p. 7) | Workflows actualisés : Python CPU, Pytest, Ruff, notebooks, ESLint, tests HTTP frontend, build React et conteneurs | Contrôler l'exécution distante après validation du push ; les succès locaux ne la remplacent pas |
| Ressources et latence (cadrage p. 2 et 4) | Benchmarks procéduraux réels : U-Net ONNX médian 3,48 ms, ResNet18 13,46 ms ; RSS observé respectivement 99,38 et 153,12 Mio | Conditions de charge différentes ; vérifier les latences navigateur séparément, aucune assimilation à une mesure réseau ou un maximum allocateur |
| Rapport LaTeX/PDF et démo sans slides (guide p. 7, 10–11) | Source LaTeX et générateur depuis preuves, PDF réellement compilé et vérifié avec figures | Régénération après la suite et revue humaine ; répéter la démo 15–20 minutes, sans diaporama |

Les scores de classe et les boîtes de détection du guide sont à contextualiser
pour la colorisation : ne pas fabriquer de probabilités de classes pour ce
modèle. Le cadrage prévoit une comparaison visuelle avant/après.

## Ordre de poursuite

Le full ResNet18 (cinq époques, meilleur checkpoint à l'époque 4), les
ablations, la CVAE et le premier calcul FID/IS sont terminés. Les trois
validations filtrées complètes et la comparaison LPIPS commune sont terminées.
Les deux critères prévus avant test sélectionnent ResNet18 : MAE complète
0,06529 contre 0,06927 pour U-Net, LPIPS commun 0,14264 contre 0,15982.
Le SSIM reste légèrement inférieur : il faut conserver ce compromis.

1. Les évaluations sur le test **filtré de 4 997 images**, le FID/IS filtré et
   l'export sélectionné sont terminés. Le PDF contient leurs résultats.
   Ce n'est pas le benchmark officiel complet de 5 000 images.
   Voir `RESULTATS_FILTRES_2026-11-27.md` et le protocole de revue.
2. Les sauvegardes datasets, modèles et tracking, y compris le nouveau run
   filtré, sont terminées. Les nouveaux manifestes/export et la CVAE sont
   synchronisés avec le remote local `completion-backup` (commande DVC vérifiée).
3. Le nouvel export et les métriques filtrées sont vérifiés ; la recette HTTP
   sert bien ResNet18 époque 4. Compose est désormais aligné sur cet export.
4. Après les calculs Python, construire et tester Docker si les ressources le permettent ;
   contrôler le modèle effectivement chargé via les métadonnées de l'API.
   Le mode explicite de mémoire limitée exige 1 200 Mio de RAM et 2 048 Mio
   de swap libre, puis construit les trois images séquentiellement.
5. Onze contrôles HTTP et navigateur sont passés, voir `RECETTE_LIVRAISON_2026-11-27.md`.
   Vérifier encore la webcam physique et répéter la démonstration de 15–20 minutes.
6. Relire le PDF régénéré, contrôler les fichiers Git, puis obtenir validation
   avant le push et vérifier ensuite les workflows distants.

La commande `scripts/status_project.py` affiche maintenant l'activité réelle
des processus, la RAM disponible et la dernière progression de l'étape courante.
Une phase enregistrée peut être ancienne : consulter aussi le champ `active`.

Le guide p. 7 précise que `dvc.yaml` est optionnel. Le versioning effectif
des données et des checkpoints reste obligatoire ; un `dvc.lock` absent
ne constitue donc pas, à lui seul, une non-conformité.
