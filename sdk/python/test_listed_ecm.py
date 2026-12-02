"""A listed (plaintext) ECM is applied only on a software-anchor device the platform reports as insecure."""

import hashlib
import pathlib

import pytest

from ephapsys.agent import TrustedAgent

EPH = {"variant": "multiplicative", "phi": "identity", "epsilon": 0.3909, "lambda0": 0.155, "hidden_dim": 1024}


def _agent(tmp_path, monkeypatch, *, anchor_mode, ecm_bytes=b"ecm-tensor", listed_sha=None, strict=False):
    agent = TrustedAgent.__new__(TrustedAgent)  # no network: the manifest and downloads are stubbed below
    agent.agent_id = "agent_inst_test"
    model_dir = pathlib.Path(tmp_path) / "cache"
    model_dir.mkdir()
    ecm_file = model_dir / "m1__ecm.pt"
    ecm_file.write_bytes(ecm_bytes)
    sha = listed_sha if listed_sha is not None else hashlib.sha256(ecm_bytes).hexdigest()
    arts = {
        "config.json": {"file_name": "config.json", "sha256": ""},
        "ecm": {"file_name": "m1__ecm.pt", "sha256": sha},
    }
    manifest = {"models": [{"id": "m1", "kind": "language", "artifact_urls": arts, "ephaptic": EPH}]}
    monkeypatch.setattr(agent, "_fetch_manifest", lambda *a, **k: manifest, raising=False)
    monkeypatch.setattr(agent, "_cache_dir", lambda: model_dir, raising=False)
    monkeypatch.setattr(agent, "_gcp_kms_enabled", lambda: False, raising=False)
    monkeypatch.setattr(agent, "_pkcs11_enabled", lambda: strict, raising=False)
    monkeypatch.setattr(agent, "_check_native_sie_entry", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(agent, "_fetch_signed_artifact_urls", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(agent, "_prepare_artifacts_parallel",
                        lambda mid, a, d: {"config.json": str(d / "config.json"), "ecm": str(ecm_file)}, raising=False)
    monkeypatch.setattr(agent, "_load_adapt_state", lambda kind: {"lambda_scale": 1.0}, raising=False)
    monkeypatch.setattr(agent, "_find_gguf_path", lambda rt: None, raising=False)
    monkeypatch.setattr(agent, "get_anchor_mode", lambda: anchor_mode, raising=False)
    return agent, ecm_file


def test_insecure_device_applies_the_listed_ecm_with_manifest_settings(tmp_path, monkeypatch):
    agent, ecm_file = _agent(tmp_path, monkeypatch, anchor_mode=("none", "insecure"))
    rt = agent._build_runtime()["language"]
    assert rt["ecm_path"] == str(ecm_file)
    assert rt["ephaptic"] == EPH


def test_secure_device_ignores_a_listed_ecm(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, anchor_mode=("hsm", "secure"))
    rt = agent._build_runtime()["language"]
    assert "ecm_path" not in rt


def test_strict_sie_device_ignores_a_listed_ecm_even_if_reported_insecure(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, anchor_mode=("none", "insecure"), strict=True)
    rt = agent._build_runtime()["language"]
    assert "ecm_path" not in rt


def test_unknown_anchor_mode_counts_as_secure(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, anchor_mode=("none", "insecure"))

    def boom():
        raise RuntimeError("status unavailable")

    monkeypatch.setattr(agent, "get_anchor_mode", boom, raising=False)
    rt = agent._build_runtime()["language"]
    assert "ecm_path" not in rt


def test_digest_mismatch_is_refused(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, anchor_mode=("none", "insecure"), listed_sha="0" * 64)
    with pytest.raises(RuntimeError, match="digest mismatch"):
        agent._build_runtime()


def test_missing_digest_is_refused(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, anchor_mode=("none", "insecure"), listed_sha="")
    with pytest.raises(RuntimeError, match="no digest"):
        agent._build_runtime()


def test_ecm_json_alone_is_not_an_ecm():
    assert TrustedAgent._listed_ecm({"ecm.json": {"file_name": "ecm.json"}}) is None
    assert TrustedAgent._listed_ecm({"ecm": {"file_name": "x__ecm.pt"}}) == "ecm"
    assert TrustedAgent._listed_ecm({"weights": {"file_name": "m__ecm.pt"}}) == "weights"
