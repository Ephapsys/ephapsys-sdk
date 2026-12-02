"""Two downloads of the same artifact at once both succeed (each has its own temp file)."""

import http.server
import pathlib
import threading
import time

from ephapsys.agent import TrustedAgent

BODY = b"x" * (512 * 1024)


class _SlowHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        for i in range(0, len(BODY), 64 * 1024):
            self.wfile.write(BODY[i:i + 64 * 1024])
            time.sleep(0.02)  # keep both downloads in flight together

    def log_message(self, *args):
        pass


def test_two_concurrent_downloads_of_one_file_both_succeed(tmp_path, monkeypatch):
    monkeypatch.setenv("AOC_DOWNLOAD_RETRIES", "1")  # a collision must not be hidden by a retry
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/model.safetensors"
    dst = pathlib.Path(tmp_path) / "model.safetensors"
    agent = TrustedAgent.__new__(TrustedAgent)  # the download helper needs no agent state
    errors = []

    def fetch():
        try:
            agent._download_http_with_retry(url, dst)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=fetch) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
    finally:
        server.shutdown()

    assert errors == []
    assert dst.read_bytes() == BODY
    assert not list(pathlib.Path(tmp_path).glob("*.part"))
