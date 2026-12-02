"""ModulatorClient heartbeat: one-shot report and the background thread."""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))

import pytest

from ephapsys import modulation
from ephapsys.modulation import ModulatorClient


class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"ok": True, "last_heartbeat": 1}
        self.text = text or str(self._payload)

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        return self._payload


class _Server:
    """Records heartbeat posts; responses can be scripted."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [])
        self.event = threading.Event()

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": dict(json or {}), "timeout": timeout})
        self.event.set()
        if self.responses:
            r = self.responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        return _Resp()

    def wait_for(self, n, timeout=5.0):
        deadline = time.time() + timeout
        while len(self.calls) < n and time.time() < deadline:
            time.sleep(0.01)
        return len(self.calls) >= n


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", raising=False)
    c = ModulatorClient("https://aoc.example/", api_key="tok")
    yield c
    c.stop_heartbeat()


def _patch(monkeypatch, server):
    monkeypatch.setattr(modulation.requests, "post", server.post)


def test_report_heartbeat_posts_job_step_and_phase(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    res = client.report_heartbeat("job-1", step=3, phase="training")
    assert res["ok"] is True
    call = server.calls[0]
    assert call["url"] == "https://aoc.example/modulation/heartbeat"
    assert call["json"] == {"job_id": "job-1", "step": 3, "phase": "training"}
    assert call["headers"] == {"Authorization": "Bearer tok"}
    assert call["timeout"] == 10


def test_report_heartbeat_never_raises(client, monkeypatch):
    _patch(monkeypatch, _Server([ConnectionError("down"), _Resp(500, text="boom")]))
    assert client.report_heartbeat("job-1") == {}
    assert client.report_heartbeat("job-1") == {}


def test_report_heartbeat_reports_rejection(client, monkeypatch):
    _patch(monkeypatch, _Server([_Resp(409, {"detail": "job job-1 is failed (heartbeat_timeout)"})]))
    res = client.report_heartbeat("job-1")
    assert res == {"ok": False, "status_code": 409, "detail": "job job-1 is failed (heartbeat_timeout)"}


def test_interval_default_and_env(monkeypatch):
    monkeypatch.delenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", raising=False)
    assert modulation._heartbeat_interval_from_env() == 60.0
    monkeypatch.setenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", "30")
    assert modulation._heartbeat_interval_from_env() == 30.0
    monkeypatch.setenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", "nope")
    assert modulation._heartbeat_interval_from_env() == 60.0


def test_background_thread_beats_immediately_with_fresh_progress(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    client.set_heartbeat_progress(step=1, phase="loading")  # stale progress is reset on start
    assert client.start_heartbeat("job-1", interval=5) is True
    assert server.wait_for(1)
    assert server.calls[0]["json"] == {"job_id": "job-1"}
    assert client.heartbeat_active
    client.stop_heartbeat()
    assert not client.heartbeat_active


def test_background_thread_sends_progress_on_later_beats(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    # Fast loop: patch the floor by calling the loop directly with a tiny interval.
    stop = threading.Event()
    client.set_heartbeat_progress(step=7, phase="evaluating")
    t = threading.Thread(target=client._heartbeat_loop, args=("job-9", 0.01, stop), daemon=True)
    t.start()
    assert server.wait_for(3)
    stop.set()
    t.join(2)
    assert all(c["json"] == {"job_id": "job-9", "step": 7, "phase": "evaluating"} for c in server.calls)


def test_start_is_idempotent_and_switches_jobs(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    assert client.start_heartbeat("job-1", interval=60)
    first = client._hb_thread
    assert client.start_heartbeat("job-1", interval=60)
    assert client._hb_thread is first
    assert client.start_heartbeat("job-2", interval=60)
    assert client._hb_thread is not first
    assert not first.is_alive()
    assert server.wait_for(2)
    assert {c["json"]["job_id"] for c in server.calls} == {"job-1", "job-2"}


def test_interval_zero_disables(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    monkeypatch.setenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", "0")
    assert client.start_heartbeat("job-1") is False
    assert not client.heartbeat_active
    assert server.calls == []


def test_thread_stops_when_backend_rejects(client, monkeypatch, capsys):
    server = _Server([_Resp(409, {"detail": "job job-1 is failed (heartbeat_timeout); heartbeat rejected"})])
    _patch(monkeypatch, server)
    client.start_heartbeat("job-1", interval=5)
    deadline = time.time() + 5
    while client.heartbeat_active and time.time() < deadline:
        time.sleep(0.01)
    assert not client.heartbeat_active
    assert "heartbeat_timeout" in client.heartbeat_rejected
    assert "marked modulation job job-1 as failed" in capsys.readouterr().out
    assert len(server.calls) == 1


def test_thread_keeps_going_through_network_errors(client, monkeypatch):
    server = _Server([ConnectionError("x"), _Resp(503), _Resp()])
    _patch(monkeypatch, server)
    stop = threading.Event()
    t = threading.Thread(target=client._heartbeat_loop, args=("job-1", 0.01, stop), daemon=True)
    t.start()
    assert server.wait_for(4)
    stop.set()
    t.join(2)
    assert client.heartbeat_rejected is None


def test_stop_and_complete_job_stop_the_heartbeat(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    client.start_heartbeat("job-1", interval=60)
    client.stop_job("job-1", "tpl")
    assert not client.heartbeat_active
    client.start_heartbeat("job-2", interval=60)
    client.complete_job("job-2")
    assert not client.heartbeat_active


def test_stop_job_for_another_job_keeps_heartbeat(client, monkeypatch):
    _patch(monkeypatch, _Server())
    client.start_heartbeat("job-1", interval=60)
    client.stop_job("old-job", "tpl")
    assert client.heartbeat_active


def test_wait_for_job_id_starts_heartbeat(client, monkeypatch):
    server = _Server()
    _patch(monkeypatch, server)
    monkeypatch.setattr(client, "get_template_or_die", lambda tid: {"Modulation": {"job_id": "job-7"}})
    tpl, job_id = client.wait_for_job_id("tpl")
    assert job_id == "job-7"
    assert client.heartbeat_active
    assert server.wait_for(1)
    assert server.calls[0]["json"]["job_id"] == "job-7"
