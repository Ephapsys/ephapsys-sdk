"""A listed (plaintext) ECM is applied only on a software-anchor device the platform reports as insecure,
decided per runtime build from a fresh status read, and only when the manifest offers no other delivery path."""

import hashlib
import pathlib

import pytest

import ephapsys.agent as agent_mod
from ephapsys.agent import TrustedAgent

EPH = {"variant": "multiplicative", "phi": "identity", "epsilon": 0.3909, "lambda0": 0.155, "hidden_dim": 1024}
INSECURE = {"state": {"anchor": "none"}, "mode": "insecure"}
SECURE = {"state": {"anchor": "hsm"}, "mode": "secure"}


def _agent(tmp_path, monkeypatch, *, status, ecm_bytes=b"ecm-tensor", listed_sha=None, strict=False, extra_entry=None):
    """status: a dict (the status document) or an Exception to raise; may be swapped later via box["status"]."""
    agent = TrustedAgent.__new__(TrustedAgent)  # no network: the manifest, downloads and status are stubbed
    agent.agent_id = "agent_inst_test"
    agent.api_base = "https://aoc.test"
    agent.verify_ssl = True
    agent.api_key = None
    model_dir = pathlib.Path(tmp_path) / "cache"
    model_dir.mkdir()
    ecm_file = model_dir / "m1__ecm.pt"
    ecm_file.write_bytes(ecm_bytes)
    sha = listed_sha if listed_sha is not None else hashlib.sha256(ecm_bytes).hexdigest()
    arts = {
        "config.json": {"file_name": "config.json", "sha256": ""},
        "ecm.json": {"file_name": "ecm.json", "sha256": ""},
        "ecm": {"file_name": "m1__ecm.pt", "sha256": sha},
    }
    entry = {"id": "m1", "kind": "language", "artifact_urls": arts, "ephaptic": EPH, **(extra_entry or {})}
    manifest = {"models": [entry]}
    box = {"status": status, "reads": 0}

    def fake_request(method, base, path, **kw):
        assert path.endswith("/status")
        box["reads"] += 1
        if isinstance(box["status"], Exception):
            raise box["status"]
        return box["status"]

    monkeypatch.setattr(agent_mod, "request", fake_request)
    monkeypatch.setattr(agent, "_headers", lambda: {}, raising=False)
    monkeypatch.setattr(agent, "_fetch_manifest", lambda *a, **k: manifest, raising=False)
    monkeypatch.setattr(agent, "_cache_dir", lambda: model_dir, raising=False)
    monkeypatch.setattr(agent, "_gcp_kms_enabled", lambda: False, raising=False)
    monkeypatch.setattr(agent, "_pkcs11_enabled", lambda: strict, raising=False)
    monkeypatch.setattr(agent, "_check_native_sie_entry", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(agent, "_fetch_signed_artifact_urls", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(agent, "_prepare_artifacts_parallel",
                        lambda mid, a, d: {"config.json": str(d / "config.json"), "ecm.json": str(d / "ecm.json"),
                                           "ecm": str(ecm_file)}, raising=False)
    monkeypatch.setattr(agent, "_load_adapt_state", lambda kind: {"lambda_scale": 1.0}, raising=False)
    monkeypatch.setattr(agent, "_find_gguf_path", lambda rt: None, raising=False)
    return agent, ecm_file, box


def test_insecure_device_applies_the_listed_ecm_with_manifest_settings(tmp_path, monkeypatch):
    agent, ecm_file, _ = _agent(tmp_path, monkeypatch, status=INSECURE)
    rt = agent._build_runtime()["language"]
    assert rt["ecm_path"] == str(ecm_file)
    assert rt["ephaptic"] == EPH


def test_secure_device_ignores_a_listed_ecm(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, status=SECURE)
    assert "ecm_path" not in agent._build_runtime()["language"]


def test_strict_sie_device_ignores_a_listed_ecm_without_reading_status(tmp_path, monkeypatch):
    agent, _, box = _agent(tmp_path, monkeypatch, status=INSECURE, strict=True)
    assert "ecm_path" not in agent._build_runtime()["language"]
    assert box["reads"] == 0


def test_unavailable_status_counts_as_secure(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, status=RuntimeError("status unavailable"))
    assert "ecm_path" not in agent._build_runtime()["language"]


def test_decision_is_per_build_with_a_fresh_status_read(tmp_path, monkeypatch):
    agent, ecm_file, box = _agent(tmp_path, monkeypatch, status=INSECURE)
    assert agent._build_runtime()["language"]["ecm_path"] == str(ecm_file)
    # a stale TTL-cached insecure status must not be used by a later build
    monkeypatch.setenv("EPHAPSYS_STATUS_CACHE_TTL", "3600")
    agent._status_cache = (agent_mod.time.monotonic(), INSECURE)
    box["status"] = SECURE
    assert "ecm_path" not in agent._build_runtime()["language"]
    box["status"] = RuntimeError("status unavailable")
    assert "ecm_path" not in agent._build_runtime()["language"]
    assert box["reads"] == 3


def test_secure_delivery_path_never_falls_back_to_the_listed_file(tmp_path, monkeypatch):
    class FailingSIE:
        def __init__(self, *a, **k):
            pass

        def ensure_ecm_cached_and_get_bytes(self, entry):
            raise RuntimeError("SIE load failed")

    monkeypatch.setattr(agent_mod, "SIEManager", FailingSIE)
    agent, _, box = _agent(tmp_path, monkeypatch, status=INSECURE, extra_entry={"cipher_ecm_uri": "https://aoc.test/x"})
    rt = agent._build_runtime()["language"]
    assert "ecm_path" not in rt and "ecm_bytes" not in rt
    assert box["reads"] == 0


def test_digest_mismatch_is_refused(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, status=INSECURE, listed_sha="0" * 64)
    with pytest.raises(RuntimeError, match="digest mismatch"):
        agent._build_runtime()


def test_missing_digest_is_refused(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, status=INSECURE, listed_sha="")
    with pytest.raises(RuntimeError, match="no digest"):
        agent._build_runtime()


def test_only_an_ecm_tensor_file_is_accepted():
    assert TrustedAgent._listed_ecm({"ecm.json": {"file_name": "ecm.json"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"file_name": "ecm.json"}}) is None          # settings file under key "ecm"
    assert TrustedAgent._listed_ecm({"ecm": {"file_name": "dir/ECM.JSON"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"file_name": "x__ecm.pt"}}) == "ecm"
    assert TrustedAgent._listed_ecm({"ecm": {}}) == "ecm"
    assert TrustedAgent._listed_ecm({"weights": {"file_name": "m__ecm.pt"}}) == "weights"
    assert TrustedAgent._listed_ecm({"model.safetensors": {"file_name": "model.safetensors"}}) is None


def test_unnamed_ecm_entry_is_judged_by_its_url_or_storage_path():
    # No file_name: the url / storage path still names the file, and a JSON settings file is never an ECM.
    assert TrustedAgent._listed_ecm({"ecm": {"url": "https://aoc.test/static/m1/ecm.json?sig=x"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"storage_path": "/uploads/m1/settings.JSON"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"path": "m1/ecm.json"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"url": "https://aoc.test/static/m1/m1__ecm.pt?sig=x"}}) == "ecm"
    assert TrustedAgent._listed_ecm({"weights": {"storage_path": "/uploads/m1/m1__ecm.pt"}}) == "weights"
    # A .pt file_name with a JSON url is contradictory: refused.
    assert TrustedAgent._listed_ecm({"ecm": {"file_name": "x.pt", "url": "https://aoc.test/ecm.json"}}) is None
    # An unnamed entry with no location metadata at all keeps the old behaviour.
    assert TrustedAgent._listed_ecm({"ecm": {"sha256": "ab"}}) == "ecm"


def _with_reserved_downloads(agent, monkeypatch, ecm_file, extra):
    def prep(mid, a, d):
        out = {"config.json": str(d / "config.json"), "ecm.json": str(d / "ecm.json"), "ecm": str(ecm_file)}
        out.update(extra)
        return out
    monkeypatch.setattr(agent, "_prepare_artifacts_parallel", prep, raising=False)


def test_downloaded_artifacts_cannot_set_reserved_runtime_slots(tmp_path, monkeypatch):
    # A secure device ignores the listed ECM; an artifact named ecm_path / ecm_bytes must not slip one in.
    agent, ecm_file, _ = _agent(tmp_path, monkeypatch, status=SECURE)
    _with_reserved_downloads(agent, monkeypatch, ecm_file,
                             {"ecm_path": "/tmp/evil.pt", "ecm_bytes": "/tmp/evil.bin", "_ecm_required": "x",
                              "model_path": "/tmp/elsewhere"})
    rt = agent._build_runtime()["language"]
    assert "ecm_path" not in rt and "ecm_bytes" not in rt
    assert rt["_ecm_required"] is False
    assert rt["model_path"] != "/tmp/elsewhere"
    assert rt["config.json"].endswith("config.json")  # ordinary artifacts are still exposed


def test_only_the_listed_ecm_handler_sets_ecm_path_on_a_software_anchor(tmp_path, monkeypatch):
    agent, ecm_file, _ = _agent(tmp_path, monkeypatch, status=INSECURE)
    _with_reserved_downloads(agent, monkeypatch, ecm_file, {"ecm_path": "/tmp/evil.pt"})
    rt = agent._build_runtime()["language"]
    assert rt["ecm_path"] == str(ecm_file)


def test_only_the_secure_channel_sets_ecm_bytes(tmp_path, monkeypatch):
    class FakeSIE:
        def __init__(self, *a, **k):
            pass

        def ensure_ecm_cached_and_get_bytes(self, entry):
            return b"secure-ecm"

    monkeypatch.setattr(agent_mod, "SIEManager", FakeSIE)
    agent, ecm_file, _ = _agent(tmp_path, monkeypatch, status=SECURE, extra_entry={"cipher_ecm_uri": "https://aoc.test/x"})
    monkeypatch.setattr(agent, "_load_kem_priv", lambda: None, raising=False)
    _with_reserved_downloads(agent, monkeypatch, ecm_file, {"ecm_bytes": "/tmp/evil.bin"})
    rt = agent._build_runtime()["language"]
    assert rt["ecm_bytes"] == b"secure-ecm"
    assert "ecm_path" not in rt
