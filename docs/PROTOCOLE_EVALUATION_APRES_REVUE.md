# Évaluation après revue des doublons — 27 novembre 2026

Les dix paires signalées ont été inspectées visuellement par l'assistant sur
quatre planches sous `reports/audit/duplicate_review_20261127`. Cela ne constitue
pas une validation utilisateur ni une notation humaine de la qualité du modèle.

Une paire est identique au niveau binaire et RGB décodé. Huit autres montrent
la même photographie ou une scène quasi identique, parfois avec compression,
tonalité ou cadrage différents. La paire `161312 / 202500` montre deux paysages
différents : elle est conservée malgré sa distance dHash de 1.

Les décisions individuelles et leur justification sont dans
`REVUE_DOUBLONS_2026-11-27.json`, liées au SHA256 de l'audit original. Une copie
de ce petit audit de métadonnées est conservée dans
`REVUE_DOUBLONS_AUDIT_2026-11-27.json` pour permettre de reconstruire le protocole.

Les nouveaux CSV sont sous `data/processed/manifests_reviewed_20261127` :

| Partition | Initial | Filtré | Exclusions connues |
|---|---:|---:|---:|
| Apprentissage | 106 458 | 106 458 | 0 |
| Validation | 11 829 | 11 823 | 6 |
| Test | 5 000 | 4 997 | 3 |

La copie du manifeste train est identique octet par octet à l'original.
Aucune image ni aucun ancien manifeste n'est supprimé ou modifié.
`excluded.csv` conserve les chemins et raisons de chaque exclusion.
Le test est désormais un **sous-ensemble filtré**, et ne doit pas être présenté
comme une mesure sur les 5 000 images officielles intégrales.

Le filtrage porte sur le contenu, avant lecture des scores de test. Il ne
nécessite pas de réentraîner les checkpoints pour les évaluer sur ce sous-ensemble.
Il ne rend pas rétroactivement indépendants les anciens scores de validation :
la sélection historique des checkpoints utilisait le manifeste initial.
La recherche dHash de rayon 1 n'est pas une preuve d'absence de tous les autres
doublons proches possibles. Ce protocole et ses limites doivent figurer au rapport.

La nouvelle tâche était initialement derrière la sauvegarde complète. Le
27 novembre, le diagnostic a confirmé une copie active mais lente (environ
8,4 Gio d'écritures DVC observées), des images sur C: sans jonction, et deux
disques physiques distincts : C: disque 1, F: disque 0. L'option explicite
`--overlap-dataset-backup` autorise maintenant les calculs sur C: pendant
la seule copie DVC connue sur F:, avec au moins 1 500 Mio de RAM disponibles
au démarrage. Tout autre calcul du premier superviseur maintient l'attente.
Les nouvelles opérations DVC attendent toujours sa fin ; Docker attend les
phases de calcul de la réévaluation. La sauvegarde n'est pas interrompue.
Elle évalue les trois modèles figés sur toute
la validation filtrée, compare LPIPS sur le même tirage de 512 images, fige
le choix avant le test filtré, puis calcule FID/IS sur la validation filtrée.
Elle exporte le modèle sélectionné et versionne les nouveaux artefacts via DVC.
Elle ne lance aucun entraînement ni push Git, ne remplace pas automatiquement
le modèle de l'application et conserve les résultats historiques.

Suivi : `python scripts/status_project.py` ; détails dans
`reports/audit/reviewed_evaluation_20261127/status.json`.
