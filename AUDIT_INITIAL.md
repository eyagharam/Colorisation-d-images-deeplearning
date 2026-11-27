# Audit initial et consolidation des vérifications

Ce fichier consolide les contrôles du 26 novembre 2026 sur le projet déjà
avancé. Il ne prétend pas décrire un dépôt vierge. Les anciennes sorties
du notebook 00 et les inventaires conservés sous `reports/audit` restent
les preuves historiques des premières installations.

L'audit actuel a commencé par l'inventaire des sources, notebooks, tests,
configurations, dépendances, Dockerfiles et workflows, avant toute correction
de cette phase. Les modifications locales précédentes n'ont pas été annulées.

## Commandes et résultats

| Commande / lecture | Résultat observé |
|---|---|
| `rg --files`, `git status --short`, lectures des modules/configurations | Changements locaux préexistants identifiés et préservés ; 12 notebooks principaux et un diagnostic |
| Lecture PyMuPDF des deux PDF du Bureau | Architecture et exigences prises en compte ; source exacte et SHA256 dans `docs/CONFORMITE_PDF.md` |
| Suite Pytest avant modifications | 84 tests passés, cinq avertissements |
| Comparaison `compare_quality` best/last, 64 images | Best époque 4 confirmé, rapport et galeries séparés |
| `compare_quality`, 512 images, LPIPS-SqueezeNet | Gain confirmé en MAE, DeltaE et LPIPS, SSIM inférieur ; détail dans `docs/FINALISATION_AUTOMATISEE.md` |
| `pip install --dry-run` puis installation FID autorisée | torchmetrics 1.8.2, torch-fidelity 0.3.0, lightning-utilities 0.15.3 ; aucun remplacement de torch |
| Téléchargement Inception officiel autorisé | 95 628 359 octets ; SHA256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2` ; extracteur réellement testé, sortie 1×2048 |
| Full ResNet18 lancé avec journaux séparés | En cours sur CPU ; 106 458 images par époque ; pas de score final annoncé |
| Contrôle psutil | 7,78 Gio RAM ; FID simultané arrêté uniquement pour préserver la mémoire ; tâches lourdes désormais séquentielles |
| `docker version`, `docker compose version` | Client 28.3.2, Compose 2.39.1 ; moteur Desktop Linux arrêté |
| `docker compose config --quiet` | Valide après corrections ; ne prouve pas le démarrage des images |
| `python -m dvc dag` | Graphe valide ; données et modèles suivis sans double propriété ; étapes historiques gelées |
| `npm run lint`, `npm test`, `npm run build` | ESLint, deux tests HTTP et build Vite validés ; JUnit Python conservé séparément |
| `python scripts/validate_notebooks.py` | Contrôle structurel à conserver dans les preuves finales ; ne signifie pas réexécution de chaque notebook |
| `scripts/build_report.py` | Rapport LaTeX réellement compilé ; pages contrôlées et figures issues des preuves |
| Ruff et Pytest après modifications | Preuve courante : `reports/audit/finalisation_checks/pytest.xml` ; suites ciblées exécutées après chaque correction de code |

## Erreurs trouvées et corrections

- Pipeline DVC encore orienté vers les anciens chemins, susceptible de
  relancer des splits/entraînements : chemins full alignés, étapes historiques
  gelées, checkpoints conservés sous leurs pointeurs `.dvc` indépendants.
- Compose utilisait un ancien modèle et installait MLflow à chaque démarrage :
  chemin explicite de l'export DVC, images multi-stage et MLflow optionnel isolé.
- Backend en une étape : séparation des dépendances/runtime, utilisateur
  non-root, santé du vrai modèle et un thread ONNX par défaut.
- Rapports d'évaluation sans SHA256 et écrasables : provenance des manifestes
  et checkpoints ajoutée, refus des sorties existantes et option sans figure.
- LPIPS/FID pouvaient télécharger implicitement leurs backbones : poids
  locaux exigés ; FID vérifie l'empreinte officielle.
- Aucun latent appris dans le modèle déterministe : extension CVAE séparée,
  tests d'apprentissage/export/interpolation et activation conditionnelle.
- Frontend monolithique sans lint/tests HTTP : composants et service dédiés,
  ESLint 10, tests de transport, gestion des erreurs des exemples.
- ESLint 9 s'est révélé hors support et son plugin React incompatible avec
  ESLint 10 : remplacés par ESLint 10 à suivi JSX natif, selon sa documentation
  officielle. Import React inutilisé corrigé après le premier lint.
- Le premier build Vite dans le sandbox était bloqué par l'accès aux parents :
  relance avec autorisation d'exécution appropriée, build réussi sans changer
  de dépendances pour contourner cette restriction.
- Première compilation LaTeX : `mathbb` non défini, corrigé par `amssymb`.
  Les fontes Latin Modern du compilateur remplacent la dépendance à Arial.

## Ce qui n'est pas encore prouvé

Actualisation du 27 novembre : le full ResNet18, les deux ablations pilotes,
la CVAE pilote, les exports correspondants, le candidat Registry et le FID/IS
historique sont terminés. L'audit et la revue des doublons ont conduit à un
protocole filtré distinct (11 823 validation, 4 997 test) sans modifier le train.
Les trois validations filtrées et LPIPS commun sur 512 images sont terminés.
Le choix ResNet18 est enregistré avant les tests ; U-Net a terminé son test,
les autres évaluations et FID/IS filtrés restent en cours ou en attente.
Les fichiers sous `reports/audit/reviewed_evaluation_20261127/` font foi pour
les étapes terminées et leur provenance ; les scores historiques sont conservés.

La sauvegarde locale des modèles est terminée, celle des datasets est encore
en cours ; la sauvegarde tracking et Docker restent à vérifier ensuite.
La webcam réelle, la qualité des photographies et l'état CI distant exigent
des preuves supplémentaires. Aucun commit ni push de cette phase n'est effectué.

Commandes supplémentaires exécutées : `python -X utf8 scripts/status_project.py`
(vérification des processus par commande, RAM actuelle et journal de l'étape),
`python -X utf8 scripts/build_report.py` (PDF recompilé avec les résultats
filtrés disponibles), `python -m ruff check src backend tests scripts/status_project.py`
(succès) et `git diff --check` (succès, avertissements CRLF uniquement).
Le suivi des exigences est actualisé dans `docs/CONFORMITE_PDF.md` ; la trame
`docs/DEMONSTRATION_15_20_MIN.md` prépare la démonstration sans la déclarer validée.

La suite complète `python -m pytest -q tests backend/tests
--junitxml=reports/audit/finalisation_checks/pytest_reviewed.xml` s'est terminée :
**103 tests réussis, 8 avertissements, 50,27 secondes**. Aucun échec. Les
avertissements concernent la dépréciation multipart/ONNX, les gardes de forme
du traçage ONNX de fixture, le PSNR infini sur images identiques et le clipping
Lab vers RGB. Ils restent visibles dans la sortie et le rapport JUnit.

Actualisation suivante du 27 novembre : les trois tests filtrés de 4 997 images,
le FID/IS filtré de 2 048 images et l'export sélectionné sont maintenant terminés.
Le worker attend la fin du premier superviseur avant ses commandes DVC.
La copie dataset est encore active : 18 139,9 Mio d'écritures cumulées du
processus DVC observées, puis 4,27 Mio supplémentaires sur trois secondes.
Ces compteurs prouvent une activité, pas un pourcentage de sauvegarde validée.
RAM disponible au contrôle : environ 1 430 Mio ; Docker n'est pas lancé.

`python -m ruff check scripts/build_report.py`, compilation Tectonic et
contrôles de cohérence du JSON de preuves réussis : trois tests complets,
103 tests logiciels sans échec, SHA256 du checkpoint sélectionné identique à
celui de l'export. Aucun avertissement TeX de débordement. Le bilan lisible est
`docs/RESULTATS_FILTRES_2026-11-27.md`, avec les limites du protocole filtré.

## Finalisation de livraison du 27 novembre

- Les opérations DVC différées sont terminées, de même que la sauvegarde des
  datasets et des modèles. Le contrôle explicite `python -m dvc status --cloud
  -r completion-backup data/processed/manifests_reviewed_20261127.dvc
  models/export/reviewed_selected_20261127.dvc models/export/latent_resnet18_pilot.dvc`
  renvoie « Cache and remote 'completion-backup' are in sync. ». La première
  tentative sans `-r` a signalé l'absence de remote par défaut ; aucun réglage
  utilisateur n'a été modifié pour contourner cette configuration locale.
- Le run MLflow filtré `149112e442bb4d7b9760e7db137684a6` est terminé.
  Une seconde sauvegarde cohérente inclut ses nouvelles métriques et artefacts :
  `F:/Colorisation_COCO/tracking-backup-reviewed-149112e442bb4d7b9760e7db137684a6`,
  590 404 156 octets, manifeste SHA256 par fichier. La première sauvegarde
  préexistante est conservée.
- `npm.cmd run lint`, `npm.cmd test` et `npm.cmd run build` réussis depuis
  `frontend` : deux tests de transport, 1 582 modules compilés. Le premier
  build dans le sandbox était refusé en lecture ; le build autorisé a réussi.
- `node scripts/browser_smoke.mjs` : onze contrôles HTTP/Chrome headless
  réussis avec le vrai modèle sélectionné, upload, PNG, comparateur, variantes
  et latences ; aucun test de webcam physique. Preuves légères versionnables
  sous `docs/evidence`, capture inspectée visuellement.
- Le lanceur `scripts/start_local.ps1` retrouve la racine du projet et lance
  les services au premier plan ; syntaxe vérifiée par le parseur PowerShell.
  Les serveurs temporaires de recette ont ensuite été arrêtés après contrôle
  de leur identité ; un PID réutilisé ne peut pas arrêter une autre application.
- La suite complète finale est passée : **110 tests, 8 avertissements, aucun
  échec, 39,98 secondes**. JUnit : `reports/audit/finalisation_checks/pytest_reviewed.xml`.
  Ruff et validation structurelle des treize notebooks réussis. Aucune
  réexécution d'entraînement dans les notebooks pendant cette finalisation.
- Docker : WSL 2 présent, moteur initialement arrêté. Le seuil standard de
  2 300 Mio a bloqué les premières tentatives. Après vérification de plus de
  8 Go de swap libre et fin des calculs, le mode explicite de mémoire limitée
  exige 1 200 Mio de RAM et 2 048 Mio de swap libre ; cinq tests couvrent ces
  gardes. Le moteur a démarré et les builds séquentiels sont en cours.
  Le statut réel est `reports/audit/delivery_20261127/docker.json`.
- Le téléchargement ONNX Runtime est lent. Un essai de cache Windows a
  échoué sur la résolution DNS du CDN PyPI ; une requête DNS ponctuelle a
  résolu le nom sans changer Windows, mais le transfert de diagnostic ne
  gagnait pas de temps et a été arrêté. Les fichiers partiels sont conservés
  sous `.tools`, hors Git ; le build Docker initial continue.
- Préparation Git : 115 fichiers contrôlés à ce stade, aucun dataset ni poids
  de modèle binaire. Les plus gros fichiers sont le PDF (~160 Ko), la capture
  navigateur (~149 Ko) et le lockfile npm (~95 Ko). Aucun push effectué.

## Recette Docker achevée

Le 27 novembre à 14:33:35 (Paris), la suite a enregistré
`automated_delivery_finished`. La première tentative avait construit le backend,
puis échoué sur la résolution DNS de `production.cloudfront.docker.com` pour
les bases Node/nginx. Les journaux ont été copiés dans un dossier d'essai daté
avant la reprise ; la résolution DNS est redevenue disponible sans changement
des paramètres système. Le backend en cache a été réutilisé, puis le frontend
et MLflow ont été construits avec succès.

- Trois images Linux amd64 construites ; identifiants et tailles enregistrés
  par `python scripts/collect_docker_evidence.py` dans
  `docs/evidence/docker_images_20261127.json`.
- `docker compose up -d --wait` réussi ; `docker compose ps` confirme le
  backend healthy et le frontend actif, ports limités à 127.0.0.1.
- Quatre endpoints vérifiés par HTTP avec le vrai export ResNet18 époque 4,
  version `unet-coco128-epoch4-bc04ae52`. PNG de sortie et dimensions conservées.
- `node scripts/browser_smoke.mjs` avec le libellé `SMOKE_ENVIRONMENT` défini
  à `Docker Compose (FastAPI + nginx)` : onze
  contrôles réussis, y compris erreurs d'upload, galerie, fichier local,
  comparateur, variantes et téléchargement PNG. Capture inspectée visuellement.
- L'image MLflow a passé santé, création d'expérience et création/lecture
  Registry dans un conteneur temporaire sans volume Windows. Ce seul conteneur
  de test a été arrêté et supprimé ; aucun dataset ou checkpoint supprimé.
- `docker compose exec -T backend python -m pip freeze` conserve les versions
  effectives Linux. La recette de l'interface Windows MLflow sur 5002 a aussi
  vérifié types MIME, run filtré terminé et modèle Registry enregistré.
- Le suivi distingue maintenant la phase d'échec historique d'une tentative
  active, et n'annonce la fin qu'après le statut final du superviseur.
- Le rapport LaTeX est recompilé avec les preuves Docker, les 110 tests
  Python déjà réussis et la capture réelle ; aucune nouvelle exécution longue.

Restent la webcam physique, l'acceptation visuelle par l'utilisateur et les
workflows GitHub après autorisation du push. Les performances sur les photos
argentiques restent une limite documentée, pas une qualité déclarée acquise.

Le plan, les commandes de suivi et les conditions d'arrêt se trouvent dans
`docs/FINALISATION_AUTOMATISEE.md`. Exécuter les notebooks dans l'ordre
00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 ; le 12 sert
au diagnostic. Ne pas les relancer aveuglément pendant le calcul en cours.
