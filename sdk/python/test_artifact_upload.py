"""Artifact upload: one streamed file per request, retries, fail loud on required files."""
import email.parser
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

from ephapsys import modulation
from ephapsys.modulation import ArtifactUploadError, ModulatorClient


class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or str(self._payload)

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        return self._payload


def _parse(content_type, raw):
    msg = email.parser.BytesParser().parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw)
    fields, files = {}, {}
    for part in msg.get_payload():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True)
        if filename:
            files[name] = (filename, payload)
        else:
            fields[name] = payload.decode()
    return fields, files


class _Server:
    """Fake AOC: records every POST; upload answers can be scripted per filename."""

    def __init__(self, upload_script=None):
        self.uploads = []           # (filename, fields, bytes)
        self.other = []             # urls of non-upload posts
        self.upload_script = dict(upload_script or {})

    def post(self, url, headers=None, data=None, json=None, timeout=None, **kw):
        if url.endswith("/modulation/artifacts/upload"):
            raw = b"".join(data)
            assert len(raw) == data.len  # Content-Length must match the body
            fields, files = _parse(headers["Content-Type"], raw)
            fname, content = files["files"]
            self.uploads.append((fname, fields, content))
            script = self.upload_script.get(fname)
            if script:
                r = script.pop(0)
                if isinstance(r, Exception):
                    raise r
                if r is not None:
                    return r
            return _Resp(200, {"ok": True, "artifacts": {fname: {"url": f"https://aoc/{fname}", "sha256": "sha256:x"}}})
        self.other.append(url)
        return _Resp(200, {"ok": True})


@pytest.fixture()
def server(monkeypatch):
    s = _Server()
    monkeypatch.setattr(modulation.requests, "post", s.post)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    for name in ("EPHAPSYS_UPLOAD_ATTEMPTS", "EPHAPSYS_UPLOAD_BACKOFF_SECONDS", "EPHAPSYS_MAX_SHARD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", "0")
    return s


def _files(tmp_path, **contents):
    paths = []
    for name, data in contents.items():
        p = tmp_path / name.replace("__", ".")
        p.write_bytes(data)
        paths.append(str(p))
    return paths


def test_streamed_body_is_valid_multipart(tmp_path):
    data = os.urandom((8 << 20) + 123)  # more than one chunk
    p = tmp_path / "model.safetensors"
    p.write_bytes(data)
    body = modulation._MultipartFileBody({"model_id": "m1", "job_id": "j1"}, "files", str(p), "model.safetensors")
    raw = b"".join(body)
    assert len(raw) == body.len
    fields, files = _parse(body.content_type, raw)
    assert fields == {"model_id": "m1", "job_id": "j1"}
    assert files["files"] == ("model.safetensors", data)


def test_one_request_per_file_with_job_id(server, tmp_path):
    paths = _files(tmp_path, model__safetensors=b"w" * 100, config__json=b"{}", ecm__pt=b"e")
    urls = ModulatorClient.upload_artifacts("https://aoc/", "tok", "m1", paths, job_id="j1")
    assert [u[0] for u in server.uploads] == ["model.safetensors", "config.json", "ecm.pt"]
    assert all(u[1] == {"model_id": "m1", "job_id": "j1"} for u in server.uploads)
    assert server.uploads[0][2] == b"w" * 100
    assert set(urls) == {"model.safetensors", "config.json", "ecm.pt"}


def test_transient_failures_are_retried(server, tmp_path):
    import requests
    server.upload_script["model.safetensors"] = [requests.ConnectionError("reset"), _Resp(503, text="busy"), None]
    paths = _files(tmp_path, model__safetensors=b"w")
    urls = ModulatorClient.upload_artifacts("https://aoc", "tok", "m1", paths)
    assert len(server.uploads) == 3
    assert "model.safetensors" in urls


def test_required_file_raises_after_retries(server, tmp_path, monkeypatch):
    monkeypatch.setenv("EPHAPSYS_UPLOAD_ATTEMPTS", "3")
    server.upload_script["model.safetensors"] = [_Resp(500, text="disk full")] * 3
    paths = _files(tmp_path, config__json=b"{}", model__safetensors=b"w", ecm__pt=b"e")
    with pytest.raises(ArtifactUploadError) as exc:
        ModulatorClient.upload_artifacts("https://aoc", "tok", "m1", paths)
    assert list(exc.value.failed) == ["model.safetensors"]
    assert list(exc.value.uploaded) == ["config.json"]
    assert [u[0] for u in server.uploads] == ["config.json"] + ["model.safetensors"] * 3  # stops at the failure


def test_non_retryable_answer_fails_at_once(server, tmp_path):
    server.upload_script["model.safetensors"] = [_Resp(409, text="job has been marked failed")]
    with pytest.raises(ArtifactUploadError, match="409"):
        ModulatorClient.upload_artifacts("https://aoc", "tok", "m1", _files(tmp_path, model__safetensors=b"w"))
    assert len(server.uploads) == 1


def test_optional_file_failure_only_warns(server, tmp_path, capsys):
    server.upload_script["loss.png"] = [_Resp(500)] * 4
    paths = _files(tmp_path, model__safetensors=b"w", loss__png=b"p")
    urls = ModulatorClient.upload_artifacts("https://aoc", "tok", "m1", paths, required=paths[:1])
    assert list(urls) == ["model.safetensors"]
    assert "Optional artifact loss.png was not uploaded" in capsys.readouterr().out


def test_server_that_does_not_record_the_file_counts_as_failure(server, tmp_path, monkeypatch):
    monkeypatch.setenv("EPHAPSYS_UPLOAD_ATTEMPTS", "2")
    server.upload_script["model.safetensors"] = [_Resp(200, {"ok": True, "artifacts": {}})] * 2
    with pytest.raises(ArtifactUploadError):
        ModulatorClient.upload_artifacts("https://aoc", "tok", "m1", _files(tmp_path, model__safetensors=b"w"))


# ---------------------------------------------------------------- finalize


class _Model(torch.nn.Module):
    """Stands in for a transformers model: one Λ parameter, sharded save."""

    def __init__(self):
        super().__init__()
        self.lambda_ecm = torch.nn.Parameter(torch.eye(2))
        self.shard_size_seen = None

    def save_pretrained(self, outdir, max_shard_size=None):
        self.shard_size_seen = max_shard_size
        open(os.path.join(outdir, "model-00001-of-00002.safetensors"), "wb").write(b"a")
        open(os.path.join(outdir, "model-00002-of-00002.safetensors"), "wb").write(b"b")
        open(os.path.join(outdir, "model.safetensors.index.json"), "w").write("{}")
        open(os.path.join(outdir, "config.json"), "w").write("{}")


class _Processor:
    def save_pretrained(self, outdir):
        open(os.path.join(outdir, "tokenizer.json"), "w").write("{}")


def _finalize(client, tmp_path, model):
    return client.finalize_and_certify(
        str(tmp_path / "run"), model, _Processor(), {"accuracy": 0.5, "loss": 1.0, "perplexity": 2.7},
        "multiplicative", "job-1", "model_temp_x",
        indispensability_metrics={"separation_ratio": 10.0},
    )


def test_finalize_never_finishes_without_the_weights(server, tmp_path, monkeypatch):
    monkeypatch.setenv("EPHAPSYS_UPLOAD_ATTEMPTS", "2")
    server.upload_script["model-00002-of-00002.safetensors"] = [_Resp(502)] * 2
    client = ModulatorClient("https://aoc", api_key="tok")
    with pytest.raises(ArtifactUploadError):
        _finalize(client, tmp_path, _Model())
    assert not any(u.endswith("/certify") or u.endswith("/modulation/finish") for u in server.other)


def test_finalize_uploads_everything_then_finishes(server, tmp_path):
    client = ModulatorClient("https://aoc", api_key="tok")
    model = _Model()
    _finalize(client, tmp_path, model)
    assert model.shard_size_seen == "5GB"
    uploaded = {u[0] for u in server.uploads}
    assert {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
            "model.safetensors.index.json", "config.json", "tokenizer.json",
            "ecm.pt", "ecm.json", "metrics.json", "indispensability.json"} <= uploaded
    assert any(u.endswith("/modulation/finish") for u in server.other)


def test_finalize_tolerates_an_optional_report_failure(server, tmp_path):
    server.upload_script["report.md"] = [_Resp(500)] * 4
    client = ModulatorClient("https://aoc", api_key="tok")
    _finalize(client, tmp_path, _Model())
    assert any(u.endswith("/modulation/finish") for u in server.other)
