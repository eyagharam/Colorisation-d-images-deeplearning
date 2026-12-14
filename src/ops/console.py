"""Console setup shared by the ``python -m src.ops.*`` commands."""
import sys


def utf8_console():
    """MLflow prints emoji (e.g. run links); a Windows cp1252 console would crash on them."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
