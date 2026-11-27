# Démonstration technique de 15 à 20 minutes

Trame préparée pour le guide du professeur, sans diaporama. Ce document
prépare la recette ; il ne certifie pas une démonstration déjà effectuée.
Attendre la fin des calculs avant de démarrer les services sur cette machine
de 8 Go de RAM. Ne pas relancer un entraînement pendant la soutenance.

## 0–3 min : problème et données

Présenter le dépôt dans VS Code : entrée en niveaux de gris, prédiction
des deux canaux Lab a/b, restitution avec la luminance de l'image originale.
Préciser qu'une couleur plausible n'est pas nécessairement la couleur réelle.
Montrer les audits de décodage des 118 287 images train2017 et 5 000 val2017.

Expliquer les 106 458 images d'apprentissage, la validation interne et
l'utilisation de val2017 comme réserve de test. Présenter la revue de
doublons : le train reste inchangé, six cibles de validation et trois cibles
de test ont été écartées. Le test filtré comprend 4 997 images ; ce n'est
pas un score sur le benchmark officiel complet. Le filtrage est postérieur
aux premières expériences, ce qui reste une limite à annoncer.

## 3–7 min : modèles et résultats

Ouvrir `rapport_technique.pdf` et une galerie de comparaison figée sous
`reports/audit/reviewed_evaluation_20261127/comparison512/`.
Comparer U-Net, Pix2Pix/PatchGAN et U-Net à encodeur ResNet18 préentraîné gelé.
Les poids ImageNet servent à l'encodeur ; le décodeur apprend sur COCO.
Tous les modèles full ont vu les 106 458 images du train, avec des budgets
d'époques différents : ne pas les présenter comme un budget de calcul égal.

Montrer la sélection enregistrée dans `selection_before_test.json` :
amélioration requise à la fois en MAE sur toute la validation filtrée et
en LPIPS sur les mêmes 512 images. ResNet18 satisfait cette règle.
Lire les scores de test seulement depuis les JSON terminés ; ne pas régler
ensuite les hyperparamètres pour améliorer ce test.

Expliquer les compromis : SSIM légèrement meilleur pour l'U-Net historique,
images encore désaturées, métriques non équivalentes. Présenter le pilote
avec normalisation spectrale et le contrôle d'encodeur aléatoire, leurs
budgets et leur graine unique. Le FID sur 2 048 images est une estimation
de distribution, pas une preuve de fidélité des couleurs d'une photo.

## 7–11 min : application

Après lancement des services, ouvrir `/health` et `/model/metadata` pour
vérifier le modèle réellement servi. Une sélection dans un JSON ne change
pas à elle seule le serveur. L'application Compose est sur
`http://localhost:3000`, Swagger sur `http://127.0.0.1:8000/docs`.

1. Charger un exemple, lancer la colorisation et déplacer le comparateur.
2. Charger une photo portrait ou paysage personnelle : vérifier le cadrage
   entier et les dimensions conservées dans le PNG téléchargé.
3. Lire la latence client et la latence ONNX serveur : périmètres différents.
4. Envoyer un fichier non image via Swagger : erreur explicite attendue.
5. Montrer une réussite et une limite de couleur ; ne pas masquer les échecs.

Pour la webcam, autoriser le navigateur, capturer puis coloriser. Si aucun
périphérique n'est disponible, annoncer cette limite sans prétendre avoir
validé la webcam et poursuivre avec l'upload.

## 11–14 min : interpolation apprise

Si la CVAE optionnelle est chargée et `latent_available` vrai, activer les
variantes et comparer les positions 0, 0,5 et 1 pour la même image. Le contrôle
interpole deux vecteurs latents, pas un réglage de saturation. La CVAE a
réellement appris une correction résiduelle sur un pilote de 8 192 images.
La variation visible ne prouve ni une couleur correcte ni une meilleure
qualité sémantique. Si le modèle n'est pas chargé, le contrôle doit rester
masqué ; utiliser les exports sauvegardés pour expliquer l'expérience.

## 14–17 min : traçabilité et livraison

Ouvrir MLflow local avec `scripts/serve_mlflow.py` sur un port libre et montrer
un run terminé, ses paramètres, courbes, checkpoint et candidat Registry.
Le profil Docker MLflow utilise une base séparée ; il n'importe pas
automatiquement l'historique Windows.

Montrer les petits pointeurs `.dvc`, le cache et la sauvegarde locale F:.
Une sauvegarde sur le même ordinateur n'est pas une copie hors site.
Expliquer le montage Docker du modèle en lecture seule et les healthchecks.
Présenter les workflows de tests/builds ; un succès local ne prouve pas
une exécution GitHub Actions distante. Utiliser des captures de workflows
réellement exécutés uniquement après un push validé.

## 17–20 min : limites et questions

Ouvrir la conclusion du rapport : ressources CPU, résolution 128×128 de
prédiction des couleurs, désaturation, ambiguïté de la colorisation,
filtrage post-hoc, une graine, généralisation aux photos argentiques.
Les améliorations envisagées doivent être distinguées des expériences
effectivement réalisées. Garder une galerie et le PDF accessibles hors
ligne pour expliquer le projet si Docker ou le réseau ne fonctionne pas.

Avant la répétition, consigner date, modèle/version, navigateur, réussite
upload/galerie/PNG/webcam/variantes et incidents observés dans une note de
recette. Aucun de ces contrôles manuels n'est validé par cette trame seule.
