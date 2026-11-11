"""One-shot CLI hardware/dependency diagnostic, no mutation."""
import importlib.util
import platform
import shutil
import sys
from pathlib import Path

print('Python:',sys.version.split()[0],'OS:',platform.platform())
for name in ['torch','numpy','skimage','mlflow','dvc','onnx','onnxruntime','fastapi']:
    print(f'{name:<15}', bool(importlib.util.find_spec(name)))
for executable in ['git','docker','node','npm','nvidia-smi']:
    print(f'{executable:<15}',shutil.which(executable) or '(absent)')
try:
    import torch
    print('GPU CUDA:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Non détecté')
except ImportError:
    print('PyTorch non installé')
print('Disque disponible (GiB):',round(shutil.disk_usage(Path.cwd()).free/2**30,2))
