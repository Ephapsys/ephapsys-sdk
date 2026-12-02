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
    assert "rejected heartbeat for modulation job job-1" in capsys.readouterr().out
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


# ---------------------------------------------------------------- lifecycle cleanup and fencing

def test_thread_stops_when_job_is_gone(client, monkeypatch):
    server = _Server([_Resp(404, {"detail": "job job-1 not found"})])
    _patch(monkeypatch, server)
    client.start_heartbeat("job-1", interval=5)
    deadline = time.time() + 5
    while client.heartbeat_active and time.time() < deadline:
        time.sleep(0.01)
    assert not client.heartbeat_active
    assert client.heartbeat_rejected == "job job-1 not found"
    assert len(server.calls) == 1


def _finalize_args(job_id):
    return dict(run_dir="/tmp/x", model=None, processor=None, metrics={}, variant="additive",
                job_id=job_id, model_template_id="tpl")


@pytest.mark.parametrize("outcome", ["ok", "error", "interrupt"])
def test_finalize_and_certify_always_ends_the_heartbeat(client, monkeypatch, outcome):
    _patch(monkeypatch, _Server())

    def fake_impl(*args, **kwargs):
        assert client.heartbeat_active  # still beating during upload/finish
        if outcome == "error":
            raise RuntimeError("upload failed")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        return {"ok": True}

    monkeypatch.setattr(client, "_finalize_and_certify", fake_impl)
    client.start_heartbeat("job-1", interval=60)
    if outcome == "ok":
        assert client.finalize_and_certify(**_finalize_args("job-1")) == {"ok": True}
    else:
        with pytest.raises(RuntimeError if outcome == "error" else KeyboardInterrupt):
            client.finalize_and_certify(**_finalize_args("job-1"))
    assert not client.heartbeat_active


@pytest.mark.parametrize("exc", [None, ValueError, KeyboardInterrupt, SystemExit])
def test_heartbeat_context_manager_stops_on_any_exit(client, monkeypatch, exc):
    _patch(monkeypatch, _Server())
    if exc is None:
        with client.heartbeat("job-1", interval=60):
            assert client.heartbeat_active
    else:
        with pytest.raises(exc):
            with client.heartbeat("job-1", interval=60):
                assert client.heartbeat_active
                raise exc()
    assert not client.heartbeat_active


def test_cleanup_for_an_old_job_does_not_stop_a_newer_heartbeat(client, monkeypatch):
    _patch(monkeypatch, _Server())
    client.start_heartbeat("job-2", interval=60)
    client.stop_heartbeat("job-1")
    monkeypatch.setattr(client, "_finalize_and_certify", lambda *a, **k: None)
    client.finalize_and_certify(**_finalize_args("job-1"))
    assert client.heartbeat_active and client._hb_job_id == "job-2"


def test_old_thread_never_reports_for_a_later_job(client, monkeypatch):
    """A thread blocked in a request when the job switches must not act on its response or beat again."""
    release = threading.Event()
    calls = []

    def slow_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(json))
        if json["job_id"] == "job-1":
            release.wait(5)
            return _Resp(409, {"detail": "job job-1 is failed (heartbeat_timeout)"})
        return _Resp()

    monkeypatch.setattr(modulation.requests, "post", slow_post)
    client.start_heartbeat("job-1", interval=5)
    deadline = time.time() + 5
    while not calls and time.time() < deadline:
        time.sleep(0.01)
    old_thread = client._hb_thread
    # switch jobs while job-1's request is in flight; stop_heartbeat joins with a timeout
    monkeypatch.setattr(client, "stop_heartbeat", _nonblocking_stop(client))
    client.start_heartbeat("job-2", interval=5)
    client.set_heartbeat_progress(step=99, phase="training")
    release.set()
    old_thread.join(5)
    assert not old_thread.is_alive()
    assert client.heartbeat_rejected is None          # job-1's 409 was not recorded against job-2
    assert client.heartbeat_active and client._hb_job_id == "job-2"
    assert [c["job_id"] for c in calls].count("job-1") == 1
    assert all(c.get("step") != 99 for c in calls if c["job_id"] == "job-1")


def _nonblocking_stop(client):
    real = ModulatorClient.stop_heartbeat

    def stop(job_id=None, timeout=5.0):
        return real(client, job_id, timeout=0.01)

    return stop


def test_rejection_is_never_recorded_after_a_switch_to_a_newer_job(client, monkeypatch):
    """The generation check and the heartbeat_rejected write happen under one lock acquisition.

    A switch to a newer job is injected right after the first lock release that
    follows the 409 response. If the check and the write were separate, the
    write would land after the switch and blame the newer job.
    """

    class SwitchOnRelease:
        def __init__(self):
            self.inner = threading.Lock()
            self.armed = False

        def __enter__(self):
            self.inner.acquire()
            return self

        def __exit__(self, *exc):
            fire, self.armed = self.armed, False
            self.inner.release()
            if fire:  # what start_heartbeat("job-2") does under the lock
                with self.inner:
                    client._hb_gen += 1
                    client._hb_job_id = "job-2"
                    client.heartbeat_rejected = None
            return False

    lock = SwitchOnRelease()
    client._hb_lock = lock

    def post(url, headers=None, json=None, timeout=None):
        lock.armed = True
        return _Resp(409, {"detail": "job job-1 is failed (heartbeat_timeout)"})

    monkeypatch.setattr(modulation.requests, "post", post)
    stop = threading.Event()
    client._heartbeat_loop("job-1", 0.01, stop, client._hb_gen)
    assert client._hb_job_id == "job-2"
    assert client.heartbeat_rejected is None
