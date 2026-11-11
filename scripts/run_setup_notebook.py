"""Execute notebook 00 only, with this interpreter and a temporary kernel spec."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cwd', type=Path, default=root.parent)
    args = parser.parse_args()
    source = root / 'notebooks/00_setup_vs_code_git_dvc_mlflow.ipynb'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = root / f'reports/audit/setup_00_{stamp}_{uuid4().hex[:8]}.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    try:
        with TemporaryDirectory(prefix='coco-setup-kernel-') as folder:
            spec = Path(folder) / 'coco-audit'
            spec.mkdir()
            (spec / 'kernel.json').write_text(json.dumps({
                'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                'display_name': 'COCO audit (current interpreter)', 'language': 'python',
            }), encoding='utf-8')
            manager = KernelManager(kernel_name='coco-audit',
                                    kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]))
            NotebookClient(notebook, km=manager, timeout=300,
                           resources={'metadata': {'path': str(args.cwd.resolve())}}).execute()
    finally:
        # Preserve failure outputs too; never overwrite the source notebook or a prior run.
        with output.open('x', encoding='utf-8') as handle:
            nbformat.write(notebook, handle)
        print(f'Executed notebook: {output}', flush=True)


if __name__ == '__main__':
    main()
