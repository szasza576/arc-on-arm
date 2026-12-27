"""Tests of the web server and of the hooks for the use cases: extra settings and an own drawer."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from edge_video.config import parse_args
from edge_video.control import Controller
from edge_video.pipeline import Pipeline
from edge_video.web import WebServer


def add_speed(add):
    add("belt-speed", 30, "speed", int)


def test_extra_settings(monkeypatch):
    assert not hasattr(parse_args([]), "belt_speed")
    assert parse_args([], add_speed).belt_speed == 30
    monkeypatch.setenv("EDGE_BELT_SPEED", "40")
    assert parse_args([], add_speed).belt_speed == 40
    assert parse_args(["--belt-speed", "10"], add_speed).belt_speed == 10
    monkeypatch.setenv("EDGE_BELT_SPEED", "fast")
    with pytest.raises(SystemExit) as error:
        parse_args([], add_speed)
    assert error.value.code == 2


def test_own_drawer_is_called_for_every_streamed_picture():
    class Source:
        def read(self):
            time.sleep(0.02)
            return np.zeros((32, 64, 3), np.uint8)

        def close(self):
            pass

    class Detector:
        def detect(self, frame):
            return []

    class Publisher:
        written = 0

        def write(self, picture):
            self.written += 1
            return True

        def close(self):
            pass

    drawn, publisher = [], Publisher()
    args = parse_args(["--width", "64", "--height", "32", "--video-delay", "0"])
    pipeline = Pipeline(args, Controller(), Source(), Detector(), publisher,
                        drawer=lambda frame, detections: drawn.append(detections))
    thread = threading.Thread(target=pipeline.run, daemon=True)
    thread.start()
    time.sleep(0.3)
    pipeline.stopping.set()
    thread.join(10)
    assert publisher.written == len(drawn) > 0


@pytest.fixture
def server():
    calls = []

    def reset(body):
        calls.append(body)
        return {"count": 0}

    def bad(body):
        raise ValueError("bad value")

    def busy(body):
        raise RuntimeError("not ready")

    web = WebServer(0, "<h1>page</h1>", lambda: {"count": 3}, {"reset": reset, "bad": bad, "busy": busy})
    web.start()
    yield f"http://127.0.0.1:{web.port}", calls
    web.close()


def call(url, data=None):
    try:
        with urllib.request.urlopen(url, data, timeout=3) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_page_status_and_action(server):
    url, calls = server
    assert call(f"{url}/") == (200, b"<h1>page</h1>")
    assert call(f"{url}/api/status") == (200, b'{"count": 3}')
    assert call(f"{url}/api/reset", b"") == (200, b'{"count": 0}')
    assert call(f"{url}/api/reset", b'{"a": 1}')[0] == 200
    assert calls == [{}, {"a": 1}]


@pytest.mark.parametrize("path, body, status", [
    ("/nothing", None, 404), ("/nothing", b"{}", 404), ("/api/unknown", b"{}", 404), ("/reset", b"{}", 404),
    ("/api/reset", b"{", 400), ("/api/reset", b"[1]", 400), ("/api/bad", b"{}", 400), ("/api/busy", b"{}", 409)])
def test_errors(server, path, body, status):
    url, calls = server
    code, answer = call(url + path, body)
    assert code == status and "error" in json.loads(answer)
    assert calls == []
