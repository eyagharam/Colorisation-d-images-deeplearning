# Rapport technique LaTeX

`main.tex` est la source éditable. Les tableaux et figures sont générés depuis
les rapports JSON et SQLite existants par `scripts/build_report.py`.
Une absence de résultat est explicitement affichée ; ne pas remplir les cases
avec un score smoke ou une estimation.

```powershell
Set-Location -LiteralPath 'C:\Users\pc\Desktop\Projet_Colorisation_COCO_2017_VSCode_Complet\colorisation_coco'
& .\.venv\Scripts\python.exe -X utf8 scripts/build_report.py
```

PDF : `report/build/main.pdf` et copie `rapport_technique.pdf` à la racine.
Le manifeste `generated_artifacts.json` protège une éventuelle modification
manuelle du PDF racine contre un écrasement automatique. Le répertoire
`build` et les caches/outils de `.tools` restent hors Git.

Le compilateur portable Tectonic 0.17.0 provient de sa
[publication officielle](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0).
Archive Windows x64 : SHA256
`f61ce51f0b0ade1015b7de7ef368541c5424e9756ecbd0d7af97d6d48030845f`.
Son [installation documentée](https://tectonic-typesetting.github.io/en-US/install.html)
permet une utilisation portable sans installation système. Les fontes Latin
Modern et les paquets nécessaires sont conservés dans le cache local.

Pour reconstruire sans compilateur : `python scripts/build_report.py --no-compile`,
puis compiler `build/main.tex` avec XeLaTeX/Tectonic en conservant `facts.tex`
et les figures à côté. Les calculs et recettes automatiques sont maintenant
terminés ; le rapport signale explicitement les vérifications humaines et
la CI distante encore à effectuer.
