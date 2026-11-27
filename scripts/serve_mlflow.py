"""Launch the local MLflow UI with reliable static MIME types on Windows."""
import argparse
import mimetypes
import os
from pathlib import Path


def configure_mime_types():
    # Windows file associations can override .js with text/plain.
    mimetypes.init()
    mimetypes.add_type('text/javascript', '.js')
    mimetypes.add_type('text/css', '.css')


# Also useful when this module is imported by the focused regression test.
configure_mime_types()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Port must be between 1 and 65535')
    database = Path(__file__).resolve().parents[1] / 'mlflow.db'
    if not database.is_file():
        parser.error(f'Existing tracking database not found: {database}')
    # MLflow launches Uvicorn in a fresh Python subprocess. Its interpreter
    # loads this dedicated sitecustomize; no global Windows association changes.
    runtime = Path(__file__).resolve().parent / 'mlflow_runtime'
    previous = os.environ.get('PYTHONPATH')
    os.environ['PYTHONPATH'] = str(runtime) + (os.pathsep + previous if previous else '')
    from mlflow.cli import cli
    cli.main(args=['ui', '--backend-store-uri', 'sqlite:///' + database.as_posix(),
                   '--host', '127.0.0.1', '--port', str(args.port), '--workers', '1'])


if __name__ == '__main__':
    main()
