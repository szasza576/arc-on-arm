import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import smoke_test

DATA = smoke_test.Path(__file__).resolve().parents[2] / "data" / "Training_pics"


@pytest.fixture
def endpoint():
    """Answers per SPEC.md 8.1; boxes are returned when answer["boxes"] is set."""
    answer = {"boxes": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps([{"boxes": answer["boxes"], "anomaly_score": 0.8 if answer["boxes"] else 0.1,
                                "timings": {"inference_ms": 7.0, "total_ms": 12.0}}]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/score", answer
    server.shutdown()


def test_normal_pictures(endpoint, monkeypatch, capsys):
    url, _ = endpoint
    monkeypatch.setenv("EDGE_ENDPOINT_KEY", "test")
    assert smoke_test.main(["--url", url, "--images", str(DATA), "--count", "3", "--expect-normal"]) == 0
    out = capsys.readouterr().out
    assert out.count("anomaly_score") == 3 and "average round trip" in out and "inference 7.0 ms" in out


def test_box_fails_expect_normal(endpoint, monkeypatch):
    url, answer = endpoint
    answer["boxes"] = [{"box": {"topX": 0.1, "topY": 0.1, "bottomX": 0.2, "bottomY": 0.2}, "label": "defect",
                        "score": 0.8}]
    monkeypatch.setenv("EDGE_ENDPOINT_KEY", "test")
    args = ["--url", url, "--images", str(DATA / "0000.jpg")]
    assert smoke_test.main(args + ["--expect-normal"]) == 1
    assert smoke_test.main(args) == 0


def test_missing_key(monkeypatch, capsys):
    monkeypatch.delenv("EDGE_ENDPOINT_KEY", raising=False)
    assert smoke_test.main(["--url", "http://127.0.0.1:1/", "--images", str(DATA)]) == 2
    assert "EDGE_ENDPOINT_KEY" in capsys.readouterr().err
