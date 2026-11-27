# MLflow : page vide sous Windows — 26 novembre 2026

## Cause confirmée

Le serveur MLflow 3.10.0 répondait en 200 sur `/`, sur les fichiers statiques
et sur les API des expériences et du Registry. Le candidat était accessible.
Cependant, `mimetypes.guess_type('main.js')` renvoyait `text/plain` sur cette
machine et le serveur émettait ce type pour son fichier JavaScript.

Un diagnostic Chrome sans fenêtre, avec profil temporaire isolé, a reproduit
la page vide et capturé ce message :

```text
Refused to execute script ... because its MIME type ('text/plain') is not executable,
and strict MIME type checking is enabled.
```

L'avertissement concernant les jobs MLflow non supportés sous Windows n'était
pas la cause de ce blocage JavaScript. L'interface fonctionne après correction
alors que cet avertissement reste présent.

## Correction du projet

`scripts/serve_mlflow.py` utilise le même MLflow CLI et la même base existante,
avec adresse locale 127.0.0.1 et un seul worker. Il refuse une base absente
pour éviter de créer accidentellement un Registry vide dans un autre dossier.

Une première correction dans le processus parent ne suffisait pas : MLflow
lance Uvicorn dans un nouveau processus Python. Le lanceur transmet donc
`scripts/mlflow_runtime` par `PYTHONPATH` à ses descendants. Leur démarrage
charge le `sitecustomize.py` dédié, qui définit `.js` en `text/javascript`
et `.css` en `text/css`. Le réglage ne modifie ni les associations Windows,
ni les paquets installés, ni l'environnement global du terminal utilisateur.

## Commande à utiliser

Arrêter l'ancien serveur avec Ctrl+C dans son terminal, puis :

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe scripts/serve_mlflow.py
```

Ouvrir `http://127.0.0.1:5000`, puis Ctrl+F5 pour recharger le JavaScript.
Dans l'interface MLflow, choisir **Model training**, puis **Models** et
`coco-colorizer-unet` version 1, alias `candidate`.

Si le port est déjà occupé, arrêter le serveur concerné ou choisir un autre
port, par exemple `scripts/serve_mlflow.py --port 5002`. Ce lanceur ne démarre
aucun entraînement.

## Preuves de vérification

- Serveur de diagnostic lancé sur 5001 pour conserver le serveur utilisateur
  sur 5000 pendant la recherche ; seul le serveur de diagnostic est arrêté
  ensuite par l'assistant.
- Type servi après correction : `text/javascript; charset=utf-8`.
- Registry accessible : `coco-colorizer-unet`, version 1 conservée.
- Chrome : interface effectivement rendue, DOM de 43 494 caractères, aucune
  erreur console capturée pendant ce contrôle.
- Capture inspectée :
  `reports/audit/mlflow_fixed_browser_0w3tdsq6/ui.png` (exclue de Git).
- Tests de régression : correction d'une association `.js` erronée et
  chargement du hook dans un nouvel interpréteur Python.

La validation couvre le démarrage et le rendu de l'interface locale. Aucune
nouvelle version de modèle n'a été créée pour ce diagnostic.
