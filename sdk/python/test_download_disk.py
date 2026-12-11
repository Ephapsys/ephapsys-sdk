"""Downloads on a small disk: stale partial files are cleaned up, and a download that
cannot fit is refused before anything is written (bloxtel/Graham#68)."""

import http.server
import os
import pathlib
import subprocess
import sys
import threading
import time
from collections import namedtuple

import pytest

import ephapsys.agent as agent_mod
from ephapsys.agent import InsufficientDiskSpace, TrustedAgent

BODY = b"y" * (256 * 1024)


class _Handler(http.server.BaseHTTPRequestHandler):
    requests = 0

    def do_GET(self):  # noqa: N802
        type(self).requests += 1
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.requests = 0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/model.safetensors"
    srv.shutdown()


def _agent():
    return TrustedAgent.__new__(TrustedAgent)  # the download helper needs no agent state


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_stale_part_of_a_dead_process_is_removed(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    stale = tmp_path / f"model.safetensors.{_dead_pid()}.140000000000.part"
    stale.write_bytes(b"partial")
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY
    assert not stale.exists()


def test_part_of_a_running_process_is_kept(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    live = tmp_path / f"model.safetensors.{os.getppid()}.1.part"
    live.write_bytes(b"in flight")
    _agent()._download_http_with_retry(server, dst)
    assert live.exists()


def test_legacy_part_is_removed_only_when_old(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    legacy = tmp_path / "model.safetensors.part"
    legacy.write_bytes(b"old")
    _agent()._download_http_with_retry(server, dst)
    assert legacy.exists()  # changed just now: may be a download in flight
    old = time.time() - 3600
    os.utime(legacy, (old, old))
    _agent()._download_http_with_retry(server, dst)
    assert not legacy.exists()


def test_other_files_are_never_touched(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    keep = [tmp_path / "model.safetensors-00001-of-00001.safetensors",
            tmp_path / f"config.json.{_dead_pid()}.1.part"]
    for k in keep:
        k.write_bytes(b"k")
    _agent()._download_http_with_retry(server, dst)
    assert all(k.exists() for k in keep)


def test_download_that_cannot_fit_is_refused_without_writing(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_RETRIES", "3")
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**9, 10**9, len(BODY) - 1))
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    with pytest.raises(InsufficientDiskSpace, match="model.safetensors needs"):
        _agent()._download_http_with_retry(server, dst)
    assert _Handler.requests == 1  # not retried
    assert not dst.exists()
    assert not list(pathlib.Path(tmp_path).glob("*.part"))


def test_reserve_counts_toward_the_check(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "1")
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**9, 10**9, len(BODY) + 1024))
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    with pytest.raises(InsufficientDiskSpace):
        _agent()._download_http_with_retry(server, dst)


def test_enough_space_downloads(tmp_path, server, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**12, 0, 10**12))
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY
