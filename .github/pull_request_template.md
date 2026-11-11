## Objet de la modification

## Tests effectués
- [ ] `python -m pytest -q tests backend/tests`
- [ ] `ruff check src backend tests`
- [ ] `python scripts/validate_notebooks.py`

## Vérification MLOps
- [ ] DVC : données/poids exclus de Git
- [ ] MLflow : nouvelle run référencée dans la PR si applicable
- [ ] Aucun test final COCO consulté pour choisir des hyperparamètres
