from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import shutil
import threading
from types import SimpleNamespace

import pytest

from src.ops import encoder_weights


@contextmanager
def local_download_server(monkeypatch, truncate=False, ignore_range=False):
    if not (shutil.which('curl.exe') or shutil.which('curl')):
        pytest.skip('curl unavailable')
    payload = bytes(range(256)) * 128
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requested = self.headers.get('Range')
            requests.append(requested)
            if truncate and len(requests) == 1:
                self.send_response(200)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:4096])
                self.wfile.flush()
                self.close_connection = True
                return
            start = int(requested.removeprefix('bytes=').removesuffix('-')) if requested else 0
            if start >= len(payload):
                self.send_response(416)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if ignore_range:
                start = 0
            self.send_response(206 if requested and not ignore_range else 200)
            if requested and not ignore_range:
                self.send_header('Content-Range', f'bytes {start}-{len(payload)-1}/{len(payload)}')
            self.send_header('Content-Length', str(len(payload) - start))
            self.end_headers()
            self.wfile.write(payload[start:])

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(encoder_weights, 'URL', f'http://127.0.0.1:{server.server_port}/weights')
    monkeypatch.setattr(encoder_weights, 'SHA_PREFIX', hashlib.sha256(payload).hexdigest()[:8])
    monkeypatch.setattr(encoder_weights, 'time', SimpleNamespace(sleep=lambda _: None))
    try:
        yield payload, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_truncated_download_can_resume_on_a_later_invocation(tmp_path, monkeypatch):
    with local_download_server(monkeypatch, truncate=True) as (payload, requests):
        target = tmp_path / encoder_weights.FILENAME
        partial = target.with_name(target.name + '.part')
        with pytest.raises(RuntimeError, match='Preserved 4096 bytes'):
            encoder_weights.prepare(tmp_path, download=True, retries=0)
        assert not target.exists() and partial.read_bytes() == payload[:4096]
        status = encoder_weights.prepare(tmp_path)
        assert status['partial_bytes'] == 4096 and len(requests) == 1
        result = encoder_weights.prepare(tmp_path, download=True, retries=0)
        assert result['available'] and target.read_bytes() == payload
        assert requests == [None, 'bytes=4096-']
        assert not partial.exists()


def test_retry_continues_from_bytes_already_written(tmp_path, monkeypatch):
    with local_download_server(monkeypatch, truncate=True) as (payload, requests):
        result = encoder_weights.prepare(tmp_path, download=True, retries=1)
        assert result['sha256'] == hashlib.sha256(payload).hexdigest()
        assert requests == [None, 'bytes=4096-']


def test_ignored_range_does_not_append_or_erase_the_partial_file(tmp_path, monkeypatch):
    with local_download_server(monkeypatch, ignore_range=True) as (payload, requests):
        partial = tmp_path / (encoder_weights.FILENAME + '.part')
        partial.write_bytes(payload[:4096])
        with pytest.raises(RuntimeError, match='preserved|Preserved'):
            encoder_weights.prepare(tmp_path, download=True, retries=0)
        assert partial.read_bytes() == payload[:4096]
        assert requests == ['bytes=4096-']
        assert not (tmp_path / encoder_weights.FILENAME).exists()


def test_invalid_hash_never_publishes_weights(tmp_path, monkeypatch):
    with local_download_server(monkeypatch) as (payload, _):
        monkeypatch.setattr(encoder_weights, 'SHA_PREFIX', 'invalid-prefix')
        with pytest.raises(RuntimeError, match='incomplete or invalid'):
            encoder_weights.prepare(tmp_path, download=True, retries=0)
        assert not (tmp_path / encoder_weights.FILENAME).exists()
        assert (tmp_path / (encoder_weights.FILENAME + '.part')).read_bytes() == payload


def test_complete_partial_is_verified_and_published_without_http(tmp_path, monkeypatch):
    with local_download_server(monkeypatch) as (payload, requests):
        partial = tmp_path / (encoder_weights.FILENAME + '.part')
        partial.write_bytes(payload)
        result = encoder_weights.prepare(tmp_path, download=True)
        assert result['available'] and requests == []
        assert (tmp_path / encoder_weights.FILENAME).read_bytes() == payload


def test_valid_existing_cache_is_left_untouched(tmp_path, monkeypatch):
    with local_download_server(monkeypatch) as (payload, requests):
        target = tmp_path / encoder_weights.FILENAME
        target.write_bytes(payload)
        result = encoder_weights.prepare(tmp_path, download=True)
        assert result['available'] and requests == [] and target.read_bytes() == payload


def test_interrupt_stops_only_owned_transfer_and_keeps_partial(tmp_path, monkeypatch):
    class InterruptedTransfer:
        terminated = False

        def wait(self):
            if not self.terminated:
                raise KeyboardInterrupt
            return -15

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    transfer = InterruptedTransfer()
    monkeypatch.setattr(encoder_weights.shutil, 'which', lambda _: 'fixture-curl')
    monkeypatch.setattr(encoder_weights.subprocess, 'Popen', lambda command: transfer)
    partial = tmp_path / (encoder_weights.FILENAME + '.part')
    partial.write_bytes(b'partial')
    with pytest.raises(KeyboardInterrupt):
        encoder_weights.prepare(tmp_path, download=True)
    assert transfer.terminated
    assert partial.read_bytes() == b'partial'
    assert not (tmp_path / encoder_weights.FILENAME).exists()
