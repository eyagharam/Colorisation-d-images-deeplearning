"""MIME overrides loaded only by the dedicated MLflow launcher's subprocesses."""
import mimetypes

mimetypes.init()
mimetypes.add_type('text/javascript', '.js')
mimetypes.add_type('text/css', '.css')
