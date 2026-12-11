"""Downloads on a small disk: abandoned partial files are cleaned up, live ones never are,
and a download that cannot fit is refused (bloxtel/Graham#68)."""

import errno
import http.server
import os
import pathlib
import subprocess
import sys
import threading
import time
import uuid
from collections import namedtuple

import pytest

import ephapsys.agent as agent_mod
from ephapsys.agent import InsufficientDiskSpace, TrustedAgent

BODY = b"y" * (256 * 1024)
usage = namedtuple("usage", "total used free")
fcntl = pytest.importorskip("fcntl")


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


@pytest.fixture(autouse=True)
def _no_reserve(monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "0")


def _agent():
    return TrustedAgent.__new__(TrustedAgent)  # the download helper needs no agent state


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def _lpart(tmp_path):
    return tmp_path / f"model.safetensors.{uuid.uuid4().hex}.lpart"


def test_abandoned_locked_part_is_removed(tmp_path, server):
    dst = tmp_path / "model.safetensors"
    stale = _lpart(tmp_path)
    stale.write_bytes(b"partial")  # its writer is gone: nobody holds the lock
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY
    assert not stale.exists()


def test_live_writer_in_another_process_is_never_removed(tmp_path, server):
    # The writer's pid means nothing to the cleanup (another container); only its lock counts.
    dst = tmp_path / "model.safetensors"
    live = _lpart(tmp_path)
    live.write_bytes(b"in flight")
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl,sys,time; f=open(sys.argv[1],'ab'); fcntl.flock(f, fcntl.LOCK_EX); "
         "print('locked', flush=True); time.sleep(30)", str(live)],
        stdout=subprocess.PIPE)
    try:
        assert holder.stdout.readline().strip() == b"locked"
        _age(live, 7200)
        _agent()._download_http_with_retry(server, dst)
        assert live.exists()
    finally:
        holder.kill()
        holder.wait()
    _agent()._download_http_with_retry(server, dst)  # writer gone: now abandoned
    assert not live.exists()


def test_old_format_part_needs_a_dead_pid_and_an_hour(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_CLEAN_LEGACY_PARTS", "1")
    dst = tmp_path / "model.safetensors"
    old = tmp_path / f"model.safetensors.{_dead_pid()}.140000000000.part"
    old.write_bytes(b"partial")
    _age(old, 600)
    _agent()._download_http_with_retry(server, dst)
    assert old.exists()  # ten minutes is not enough for an unlocked file
    _age(old, 7200)
    _agent()._download_http_with_retry(server, dst)
    assert not old.exists()


def test_old_format_part_of_a_live_pid_is_kept_however_old(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_CLEAN_LEGACY_PARTS", "1")
    dst = tmp_path / "model.safetensors"
    live = tmp_path / f"model.safetensors.{os.getppid()}.1.part"
    live.write_bytes(b"in flight")
    _age(live, 7200)
    _agent()._download_http_with_retry(server, dst)
    assert live.exists()


def test_legacy_part_of_unknown_owner_is_removed_only_after_an_hour(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_CLEAN_LEGACY_PARTS", "1")
    dst = tmp_path / "model.safetensors"
    legacy = tmp_path / "model.safetensors.part"
    legacy.write_bytes(b"old")
    _age(legacy, 1800)
    _agent()._download_http_with_retry(server, dst)
    assert legacy.exists()
    _age(legacy, 7200)
    _agent()._download_http_with_retry(server, dst)
    assert not legacy.exists()


def test_malformed_pid_does_not_break_the_download(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_CLEAN_LEGACY_PARTS", "1")
    dst = tmp_path / "model.safetensors"
    odd = tmp_path / f"model.safetensors.{'9' * 40}.1.part"
    odd.write_bytes(b"x")
    _age(odd, 7200)
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY
    assert odd.exists()


def test_other_files_are_never_touched(tmp_path, server):
    dst = tmp_path / "model.safetensors"
    keep = [tmp_path / "model.safetensors-00001-of-00001.safetensors",
            tmp_path / f"config.json.{uuid.uuid4().hex}.lpart",
            tmp_path / "model.safetensors.index.json"]
    for k in keep:
        k.write_bytes(b"k")
        _age(k, 7200)
    _agent()._download_http_with_retry(server, dst)
    assert all(k.exists() for k in keep)


def test_finished_download_leaves_no_temp_file(tmp_path, server):
    dst = tmp_path / "model.safetensors"
    _agent()._download_http_with_retry(server, dst)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.safetensors"]


def test_download_that_cannot_fit_is_refused_without_retry(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_RETRIES", "3")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**9, 10**9, len(BODY) - 1))
    dst = tmp_path / "model.safetensors"
    with pytest.raises(InsufficientDiskSpace, match="model.safetensors needs"):
        _agent()._download_http_with_retry(server, dst)
    assert _Handler.requests == 1
    assert list(tmp_path.iterdir()) == []


def test_reserve_counts_toward_the_check(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "1")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**9, 10**9, len(BODY) + 1024))
    with pytest.raises(InsufficientDiskSpace):
        _agent()._download_http_with_retry(server, tmp_path / "model.safetensors")


def test_free_space_falling_during_the_write_stops_it(tmp_path, server, monkeypatch):
    # Another download takes the space after the start check passed.
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "1")
    monkeypatch.setenv("AOC_DOWNLOAD_CHUNK_KB", "8")
    monkeypatch.setattr(agent_mod, "_FREE_CHECK_BYTES", 64 * 1024)
    calls = {"n": 0}

    def disk_usage(p):
        calls["n"] += 1
        return usage(10**12, 0, 10**12 if calls["n"] == 1 else 1024)

    monkeypatch.setattr(agent_mod.shutil, "disk_usage", disk_usage)
    with pytest.raises(InsufficientDiskSpace, match="below the"):
        _agent()._download_http_with_retry(server, tmp_path / "model.safetensors")
    assert _Handler.requests == 1
    assert list(tmp_path.iterdir()) == []


def test_disk_full_while_writing_is_not_retried(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_RETRIES", "3")
    import builtins
    real_open = builtins.open

    class _Full:
        def __init__(self, f):
            self._f = f

        def write(self, b):
            raise OSError(errno.ENOSPC, "No space left on device")

        def __getattr__(self, k):
            return getattr(self._f, k)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._f.close()

    def fake_open(path, mode="r", *a, **k):
        f = real_open(path, mode, *a, **k)
        return _Full(f) if str(path).endswith(".lpart") and ("w" in mode or "x" in mode) else f

    monkeypatch.setattr(builtins, "open", fake_open)
    with pytest.raises(InsufficientDiskSpace, match="no space left"):
        _agent()._download_http_with_retry(server, tmp_path / "model.safetensors")
    assert _Handler.requests == 1
    assert list(tmp_path.iterdir()) == []


def test_enough_space_downloads(tmp_path, server, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_MIN_FREE_MB", "256")
    monkeypatch.setattr(agent_mod.shutil, "disk_usage", lambda p: usage(10**12, 0, 10**12))
    dst = tmp_path / "model.safetensors"
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY


def test_legacy_parts_are_kept_unless_opted_in(tmp_path, server):
    dst = tmp_path / "model.safetensors"
    olds = [tmp_path / "model.safetensors.part",
            tmp_path / f"model.safetensors.{_dead_pid()}.1.part"]
    for o in olds:
        o.write_bytes(b"old")
        _age(o, 86400)
    _agent()._download_http_with_retry(server, dst)
    assert all(o.exists() for o in olds)


def test_writer_restarts_when_cleanup_unlinked_its_new_file(tmp_path, server, monkeypatch):
    # A cleanup elsewhere locked and removed the new file before the writer took its lock.
    real = agent_mod._try_lock
    calls = {"n": 0}

    def racing_lock(f):
        calls["n"] += 1
        if calls["n"] == 1:
            os.unlink(f.name)
        return real(f)

    monkeypatch.setattr(agent_mod, "_try_lock", racing_lock)
    dst = tmp_path / "model.safetensors"
    _agent()._download_http_with_retry(server, dst)
    assert dst.read_bytes() == BODY
    assert calls["n"] >= 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.safetensors"]


def test_writer_restarts_when_cleanup_holds_the_lock_of_its_new_file(tmp_path, server, monkeypatch):
    # A cleanup elsewhere took the lock on the new file first: the writer leaves that file alone.
    real = agent_mod._try_lock
    calls = {"n": 0}
    held = []

    def racing_lock(f):
        calls["n"] += 1
        if calls["n"] == 1:
            other = open(f.name, "rb")
            fcntl.flock(other.fileno(), fcntl.LOCK_EX)
            held.append(other)
        return real(f)

    monkeypatch.setattr(agent_mod, "_try_lock", racing_lock)
    dst = tmp_path / "model.safetensors"
    try:
        _agent()._download_http_with_retry(server, dst)
    finally:
        for h in held:
            h.close()
    assert dst.read_bytes() == BODY
    assert calls["n"] >= 2


def test_failed_request_leaves_no_temp_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_RETRIES", "2")
    dst = tmp_path / "model.safetensors"
    with pytest.raises(RuntimeError):
        _agent()._download_http_with_retry("http://127.0.0.1:9/model.safetensors", dst)
    assert list(tmp_path.iterdir()) == []
