import json
import mimetypes
import os
from pathlib import Path
import subprocess
import sys

from scripts.serve_mlflow import configure_mime_types


def test_windows_plain_text_javascript_mapping_is_corrected():
    previous_js = mimetypes.guess_type('main.js')[0]
    previous_css = mimetypes.guess_type('main.css')[0]
    try:
        mimetypes.add_type('text/plain', '.js')
        assert mimetypes.guess_type('main.js')[0] == 'text/plain'
        configure_mime_types()
        assert mimetypes.guess_type('main.js')[0] == 'text/javascript'
        assert mimetypes.guess_type('main.css')[0] == 'text/css'
    finally:
        mimetypes.add_type(previous_js, '.js')
        mimetypes.add_type(previous_css, '.css')


def test_fresh_server_interpreter_loads_its_mime_configuration():
    runtime = Path(__file__).resolve().parents[1] / 'scripts' / 'mlflow_runtime'
    env = dict(os.environ, PYTHONPATH=str(runtime))
    result = subprocess.run([
        sys.executable, '-c',
        "import json,mimetypes,sitecustomize; print(json.dumps({"
        "'file':sitecustomize.__file__, 'js':mimetypes.guess_type('main.js')[0],"
        "'css':mimetypes.guess_type('main.css')[0]}))",
    ], env=env, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    assert Path(payload['file']).resolve() == runtime / 'sitecustomize.py'
    assert payload['js'] == 'text/javascript'
    assert payload['css'] == 'text/css'
