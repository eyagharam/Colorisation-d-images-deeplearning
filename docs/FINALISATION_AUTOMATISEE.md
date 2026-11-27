# Finalisation autorisée — 26 novembre 2026

**Bilan du 27 novembre :** les entraînements, évaluations filtrées, sauvegardes
et recettes Docker sont terminés. L'état vérifié et les preuves sont dans
[RECETTE_LIVRAISON_2026-11-27.md](RECETTE_LIVRAISON_2026-11-27.md).
Le plan ci-dessous décrit la chronologie ; il ne faut pas relancer ses étapes
déjà terminées. Restent les vérifications humaines et la publication après validation.

Le full ResNet18 est réellement lancé, pas terminé. Le superviseur attend sa
fin avant tout autre calcul lourd de modèles. L'audit de contenu en lecture
seule, sans PyTorch, a été lancé à priorité basse pour détecter tôt une fuite.
Le 27 novembre, il a été arrêté pour supprimer la concurrence disque pendant
un épisode de forte pression mémoire. Son cache SQLite est conservé et vérifié ;
le superviseur reprendra cet audit après le full. Le train n'a pas été arrêté.
Le superviseur réutilise son résultat uniquement si les SHA256 et les effectifs
des manifestes correspondent. Le statut vivant, qui fait foi, est
`reports/audit/full_resnet18_20261126/continuation/status.json`.
Ne pas relancer le train ni le superviseur sans contrôler les processus existants.

## Autorisations et ressources

L'utilisateur a explicitement autorisé le full sur CPU, les dépendances et les
poids FID, puis Docker après les calculs Python. Aucun push Git ni publication
d'image Docker n'est réalisé. Les données et anciens checkpoints sont conservés.
La machine dispose de 7,78 Gio de RAM. Le chevauchement initial du FID et du
full ne laissait que 0,86 Gio disponibles : seul ce job FID a été arrêté, ses
fichiers conservés. La suite est séquentielle, avec un thread CPU par calcul
principal. Le full demande plusieurs heures ; l'estimation du pilote n'est
pas une durée garantie. Garder le PC alimenté et éveillé.

Le full est une nouvelle expérience ImageNet, avec tête neutre, résolution
128×128, base 16, batch 2, cinq époques maximum et patience 3. Il utilise
106 458 images train et 512 images de suivi. Il ne reprend pas le pilote,
car changer la taille des sous-ensembles pendant une reprise invaliderait
le protocole. Ses sorties sont distinctes dans `models/checkpoints`.

## Ordre effectivement programmé

1. Attendre le full et vérifier `FINISHED` dans SQLite, puis l'accord
   best/last/rapport et les SHA256 des manifestes sauvegardés.
2. Auditer les 123 287 images des trois partitions, sans modification :
   SHA256 binaire, RGB décodé, candidats dHash de distance ≤1, format réel.
   Le cache SQLite permet la reprise ; les cas proches ne sont pas exclus.
3. Évaluer ResNet18 sur les 11 829 images de validation interne et comparer
   gris/U-Net/Pix2Pix/candidat sur les mêmes 512 images, avec LPIPS-SqueezeNet.
4. Exporter le candidat full en ONNX, vérifier cinq sondes de parité, mesurer
   latence/RSS, ajouter les pointeurs DVC et enregistrer un candidat séparé
   `coco-colorizer-resnet18` dans le Registry. Pas de promotion de l'ancien alias.
5. Exécuter deux ablations bornées, avant le test : ResNet18 aléatoire gelé
   contre le pilote préentraîné (mêmes budgets), puis Pix2Pix warm-start avec
   normalisation spectrale contre le warm-start sans cette option. Chacune
   utilise 8 192 images, au plus cinq époques et des sorties distinctes.
   La normalisation spectrale constitue une étude pilote, pas un résultat full.
6. Entraîner une CVAE résiduelle expérimentale sur une base gelée : cinq
   époques, 8 192 images train, 256 de suivi, latent gaussien de dimension 8,
   L1 + 0,001 KL. Tester la variation apprise et la parité ONNX avant activation.
   L'extension n'affirme ni diversité sémantique ni qualité professionnelle.
7. Calculer le FID et Inception Score des trois générateurs full sur les mêmes 2 048 images
   internes, avec Inception torch-fidelity pool3 2048. Des caractéristiques
   terminées peuvent être réutilisées si l'identité de l'expérience correspond.
   IS utilise les logits 1008 classes de torch-fidelity ; ce score ne mesure
   pas la justesse des couleurs conditionnelles.
8. Figer la sélection : ResNet18 doit battre l'U-Net full en MAE sur toute
   la validation et en LPIPS sur le tirage commun de 512 images. Évaluer les
   trois modèles sur le test officiel de 5 000 images uniquement si l'audit
   n'a trouvé ni erreur, ni doublon exact, ni candidat proche à revoir.
   Sinon, le test reste bloqué, les autres tâches poursuivent leur travail.
9. Créer une destination DVC locale séparée du cache :
   `F:/Colorisation_COCO/dvc-backup`. Copier modèles et données par DVC,
   deux transferts simultanés maximum. Sauvegarder également SQLite et les
   répertoires d'artefacts MLflow, avec un manifeste de contrôle.
10. Après les calculs Python, démarrer Docker Desktop si nécessaire et si
    au moins 2 300 Mio de RAM sont disponibles, construire les images,
    lancer Compose et vérifier les quatre endpoints avec de vrais PNG.
    Ne pas arrêter un serveur utilisateur qui occupe déjà 8000 ou 3000.
11. Régénérer le rapport LaTeX/PDF depuis les preuves réellement présentes.

## Suivre sans relancer

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -X utf8 scripts/status_project.py
```

Les journaux de chaque étape sont sous
`reports/audit/full_resnet18_20261126/continuation/`. Un statut `failed`
arrête la suite et conserve l'erreur. Une sortie existante ne doit pas être
supprimée pour masquer le problème. Le script ne redémarre pas un entraînement
interrompu : la reprise doit utiliser le dernier checkpoint compatible, après
lecture de la cause d'échec. Les PID peuvent être réutilisés après redémarrage
Windows : ne pas tuer un processus sur la seule base d'un ancien numéro.

## Livrables déjà vérifiés

- Comparaison élargie sur 512 images terminée : MAE du pilote 0,06852 contre
  0,07096 pour U-Net ; LPIPS 0,14814 contre 0,15732. SSIM inférieur : 0,91041
  contre 0,91420. Ce tirage diffère du préfixe de 512 images utilisé au suivi.
- Rapport réellement compilé : `report/build/main.pdf`, source
  `report/main.tex`, générateur `scripts/build_report.py`.
- Les figures sont issues du JSON et de SQLite. Les résultats absents sont
  signalés, pas interpolés. Le PDF est un rapport d'avancement tant que la
  suite n'est pas terminée et la recette humaine n'est pas validée.
- React possède maintenant des composants dédiés, un service HTTP,
  des tests de transport et ESLint. Les variantes latentes n'apparaissent
  que si un modèle optionnel entraîné a pu être chargé.
- Dockerfiles multi-stage, modèle en montage lecture seule, utilisateur
  non-root, santé du backend et attente du frontend. `docker compose config`
  est valide ; le moteur était arrêté lors du contrôle initial.
- Les étapes historiques DVC sont gelées : aucun `dvc repro` ne doit
  écraser les manifestes ou relancer une expérience longue par surprise.

## Recette et limites restantes

Les sauvegardes sur F: sont séparées du cache mais restent sur la même
machine ; une copie hors site protège contre sa perte complète. Les URI
d'artefacts MLflow Windows ne sont pas réécrites : restaurer les répertoires
au même emplacement, ou documenter leur migration. Les données représentent
environ 20 Go de copie locale supplémentaire ; vérifier l'espace libre.

Le service MLflow de profil Compose `tracking` utilise une base neuve dans
un volume Docker. Pour montrer les expériences Windows existantes, utiliser
`scripts/serve_mlflow.py`, pas prétendre que ce volume importe l'historique.

La webcam réelle et le jugement visuel des photos nécessitent une recette
humaine. Le test des contrôles latents sur des fixtures ne prouve pas leur
qualité sur COCO. Un build local ne remplace pas un workflow GitHub exécuté
après validation du push. Ces preuves ne sont pas inventées par l'automatisation.
