"""Check real COCO folder layout and counts without loading pixels into RAM."""
from pathlib import Path
folders={'train2017':(Path('data/raw/coco2017/train2017'),118287),
         'val2017':(Path('data/raw/coco2017/val2017'),5000)}
for name,(folder,expected) in folders.items():
    paths=list(folder.glob('*.jpg')) if folder.is_dir() else []
    print(f'{name}: {len(paths)} JPEG / {expected} attendus (COCO officiel)')
    if len(paths)!=expected:
        print('  ATTENTION: extraction partielle, miroir différent, ou mauvais dossier imbriqué.')
