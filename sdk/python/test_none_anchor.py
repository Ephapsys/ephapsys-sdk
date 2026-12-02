"""anchor=none evidence names the device, so a device-bound credential can be checked against it."""
import types

import ephapsys.agent as agent_mod


def _stub(sent):
    TA = agent_mod.TrustedAgent
    stub = types.SimpleNamespace(agent_id="agent_temp_x", api_base="https://aoc.example", verify_ssl=True)
    stub._gcp_kms_enabled = lambda: False
    stub._headers = lambda: {}
    stub._ensure_auth_pub_pem = lambda: "PEM"
    stub._using_ejbca_backend = lambda: False
    stub._adopt_instance = lambda resp: resp
    stub._collect_none_evidence = types.MethodType(TA._collect_none_evidence, stub)

    def fake_request(method, base, path, headers=None, json_body=None, verify_ssl=True):
        sent.append((method, path, json_body))
        return {"nonce_b64": "bm9uY2U="} if path.endswith("/challenge") else {"ok": True}
    return stub, fake_request


def _personalize(monkeypatch):
    sent = []
    stub, fake_request = _stub(sent)
    monkeypatch.setattr(agent_mod, "request", fake_request)
    agent_mod.TrustedAgent.personalize(stub, "none")
    (_, path, body), = [s for s in sent if s[1].endswith("/personalize")]
    assert path == "/agents/agent_temp_x/personalize"
    return body["anchor"]


def test_none_anchor_sends_the_device_id(monkeypatch):
    monkeypatch.setenv("EPHAPSYS_DEVICE_ID", "SIM-AP-0102")
    anchor = _personalize(monkeypatch)
    assert anchor["type"] == "none"
    ev = anchor["evidence"]
    assert ev["device_id"] == "SIM-AP-0102" and ev["nonce_b64"] == "bm9uY2U=" and ev["auth_pub_pem"] == "PEM"


def test_none_anchor_without_a_device_id_sends_none(monkeypatch):
    monkeypatch.delenv("EPHAPSYS_DEVICE_ID", raising=False)
    monkeypatch.delenv("HOSTNAME", raising=False)
    assert "device_id" not in _personalize(monkeypatch)["evidence"]
