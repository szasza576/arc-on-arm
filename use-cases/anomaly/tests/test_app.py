"""The app without camera, endpoint, encoder and Build HAT."""

import json
import socket
import threading
import time
import urllib.request

import numpy as np
import pytest

import anomaly_app.__main__ as app
from anomaly_app.tracker import DefectTracker
from edge_video.control import ControlLoop, LatestResult, Result
from edge_video.detector import Detection
from edge_video.pipeline import Pipeline
from fake_endpoint import serve
from legohat import Belt

DEFECTS = 3
WIDTH, HEIGHT = 320, 180


def wait_for(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)
    return condition()


def test_the_belt_does_not_depend_on_the_results():
    belt, results = Belt("fake"), LatestResult()
    belt.start()
    loop = ControlLoop(app.AnomalyController(DefectTracker(), belt), results, 0.1)
    loop.start()
    results.publish(Result(1, time.monotonic()))
    time.sleep(0.5)  # no fresh result, the control calls stop()
    loop.close()
    assert belt.status()["state"] == "running"
    assert belt.motors.calls == [("start", 30, -30)]


def test_defects_are_drawn_in_red():
    frame = np.zeros((720, 1280, 3), np.uint8)
    app.draw_defects(frame, [Detection("defect", 0.83, 0.25, 0.25, 0.5, 0.75)])
    for y, x in ((180, 480), (540, 480), (360, 320), (360, 640)):  # the middle of the four edges
        assert frame[y, x].tolist() == [0, 0, 255]
    assert not frame[360, 480].any()


class Products:
    """Grey products move from right to left, each of them with a red patch."""

    def __init__(self):
        self.count = 0

    def read(self):
        time.sleep(1 / 50)
        frame = np.full((HEIGHT, WIDTH, 3), 96, np.uint8)
        for number in range(DEFECTS):
            x = WIDTH + number * 130 - self.count * 5
            if -40 < x < WIDTH:
                frame[60:120, max(0, x):max(0, x + 40)] = 160
                frame[75:105, max(0, x + 8):max(0, x + 32)] = (0, 0, 255)
        self.count += 1
        return frame

    def close(self):
        pass


class Publisher:
    def write(self, picture):
        return True

    def close(self):
        pass


@pytest.fixture
def running_app(monkeypatch):
    """main() with a fake source, publisher, belt and endpoint. Yields the address of the web page and the belts."""
    endpoint = serve()
    threading.Thread(target=endpoint.serve_forever, daemon=True).start()
    monkeypatch.setenv("EDGE_ENDPOINT_KEY", "test")
    source, pipelines, belts, closed = Products(), [], [], []

    class RecordingBelt(Belt):
        def __init__(self, *args):
            super().__init__(*args)
            belts.append(self)

        def close(self):
            super().close()
            closed.append(True)

    def run(args, controller, drawer):
        pipelines.append(Pipeline(args, controller, source, None, Publisher(), drawer=drawer))
        pipelines[0].run()

    monkeypatch.setattr(app, "Belt", RecordingBelt)
    monkeypatch.setattr(app, "run", run)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    thread = threading.Thread(target=app.main, daemon=True, args=([
        "--width", str(WIDTH), "--height", str(HEIGHT), "--web-port", str(port), "--belt-driver", "fake",
        "--endpoint-url", f"http://127.0.0.1:{endpoint.server_port}/score"],))
    thread.start()
    assert wait_for(lambda: pipelines)
    yield f"http://127.0.0.1:{port}", belts[0], source
    pipelines[0].stopping.set()
    thread.join(10)
    endpoint.shutdown()
    endpoint.server_close()
    assert not thread.is_alive() and closed == [True]


def call(url, path, body=None):
    with urllib.request.urlopen(url + path, None if body is None else json.dumps(body).encode(), timeout=3) as answer:
        return json.loads(answer.read())


def test_counting_and_the_web_page(running_app):
    url, belt, source = running_app
    assert wait_for(lambda: source.count > (WIDTH + DEFECTS * 130) / 5 + 20)  # all of them have left
    status = call(url, "/api/status")
    assert status["defects"] == DEFECTS
    assert status["belt"] == {"state": "stopped", "speed": 30, "error": None}
    assert status["since"].endswith("Z")
    assert call(url, "/api/reset", {})["defects"] == 0
    assert call(url, "/api/start", {})["belt"]["state"] == "running"
    assert belt.motors.calls == [("start", 30, -30)]
    assert call(url, "/api/start", {"speed": 40})["belt"]["speed"] == 40
    assert call(url, "/api/stop", {})["belt"]["state"] == "stopped"
    assert belt.motors.calls[1:] == [("start", 40, -40), ("stop",)]
    with urllib.request.urlopen(url + "/", timeout=3) as page:
        assert b"Conveyor belt inspection" in page.read()
