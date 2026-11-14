"""Static syntax validation of all notebook code cells, without execution."""
import ast
from pathlib import Path
from IPython.core.inputtransformer2 import TransformerManager
import nbformat

root=Path(__file__).resolve().parents[1]
transformer = TransformerManager()
for path in sorted((root/'notebooks').glob('*.ipynb')):
    doc=nbformat.read(path,as_version=4)
    nbformat.validate(doc)
    for index,cell in enumerate(doc.cells):
        if cell.cell_type=='code':
            ast.parse(transformer.transform_cell(cell.source),filename=f'{path.name}:cell-{index}')
    print('OK',path.name)
