"""Tests without camera, endpoint and encoder. Run them in use-cases/common: python -m pytest"""

import base64
import contextlib
import ctypes
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from edge_video import v4l2
from edge_video.config import parse_args
from edge_video.control import Controller, ControlLoop, LatestResult, Result
from edge_video.detector import (
    Detection,
    DetectorUnavailable,
    EndpointDetector,
    build_request,
    open_detector,
    parse_response,
)
from edge_video.pipeline import Pipeline, draw
from edge_video.source import RateLimiter, choose_rate
from edge_video.stream import HeaderRepeater, bgr_to_nv12


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


# ---------- settings ----------

def test_command_line_wins_over_environment(monkeypatch):
    monkeypatch.setenv("EDGE_FPS", "15")
    monkeypatch.setenv("EDGE_WIDTH", "")  # an unset variable in the compose file
    assert (parse_args([]).fps, parse_args([]).width) == (15, 1280)
    assert parse_args(["--fps", "10"]).fps == 10


@pytest.mark.parametrize("name, value", [("EDGE_FPS", "fast"), ("EDGE_DETECTOR", "gpu"), ("EDGE_HEIGHT", "721")])
def test_wrong_environment_is_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit):
        parse_args([])


# ---------- camera and encoder ----------

@pytest.mark.parametrize("struct, size", [
    ("Format", 208), ("Buffer", 88), ("Plane", 64), ("PixFormatMplane", 192), ("RequestBuffers", 20),
    ("StreamParm", 204), ("Selection", 64), ("FrameInterval", 52), ("Control", 8)])
def test_struct_sizes_match_the_kernel(struct, size):
    assert ctypes.sizeof(getattr(v4l2, struct)) == size


@pytest.mark.parametrize("wanted, chosen", [(25, 30), (24, 24), (12, 15), (3, 5), (90, 60)])
def test_choose_rate(wanted, chosen):
    assert choose_rate([5, 7.5, 10, 15, 20, 24, 30, 60], wanted) == chosen


@pytest.mark.parametrize("fps, camera", [(25, 30), (30, 30), (12, 15), (3, 5)])
def test_rate_limiter(fps, camera):
    limiter = RateLimiter(fps, camera)
    noise = np.random.default_rng(0).uniform(-0.003, 0.003, camera * 20)
    accepted = [limiter.accept(100 + i / camera + noise[i]) for i in range(camera * 20)]
    assert sum(accepted) == pytest.approx(fps * 20, abs=2)


def test_nv12_layout():
    frame = np.zeros((4, 8, 3), np.uint8)
    frame[:, :4] = (255, 0, 0)  # the left half is blue
    nv12 = bgr_to_nv12(frame)
    assert nv12.shape == (6, 8)
    assert nv12[4].tolist() == [240, 110] * 2 + [128, 128] * 2


def test_stream_header_is_repeated():
    header, key, delta = b"\0\0\0\1\x67AA\0\0\0\1\x68BB", b"\0\0\0\1\x65CC", b"\0\0\0\1\x41DD"
    repeater = HeaderRepeater()
    assert repeater.process(header + key) == (header + key, True)
    assert repeater.process(delta) == (delta, False)
    assert repeater.process(key) == (header + key, True)


# ---------- detection ----------

def answer(*items):
    return json.dumps([{"boxes": [
        {"box": dict(zip(("topX", "topY", "bottomX", "bottomY"), box)), "label": "a", "score": score}
        for score, box in items]}]).encode()


def test_request_has_a_small_picture():
    body = json.loads(build_request(np.zeros((720, 1280, 3), np.uint8), 640))
    jpeg = base64.b64decode(body["input_data"]["data"][0])
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)


def test_response_merges_the_inner_box():
    # Real case: 43% overlap, the endpoint keeps both
    body = answer((0.95, (0.348, 0.425, 0.431, 0.646)), (0.44, (0.365, 0.459, 0.422, 0.596)), (0.87, (0.5, 0.4, 0.6, 0.6)))
    assert [item.score for item in parse_response(body, 0, 0.4)] == [0.95, 0.87]
    assert len(parse_response(body, 0, 0)) == 3
    assert len(parse_response(body, 0.9, 0.4)) == 1
    assert parse_response(answer(), 0, 0.4) == []


@pytest.fixture
def endpoint():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        replies, seen = [], []

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.seen.append((self.path, self.headers["Authorization"], self.client_address[1]))
            status, body, delay = self.replies.pop(0)
            time.sleep(delay)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

        def handle(self):
            with contextlib.suppress(ConnectionError):
                super().handle()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Handler, EndpointDetector(f"http://127.0.0.1:{server.server_port}/score", "secret", 0.3, 640, 0, 0.4)
    server.shutdown()
    server.server_close()


def test_endpoint_call(endpoint):
    handler, detector = endpoint
    handler.replies += [(200, answer((0.9, (0.1, 0.2, 0.3, 0.4))), 0)] * 2
    frame = np.zeros((72, 128, 3), np.uint8)
    assert detector.detect(frame) == detector.detect(frame) == [Detection("a", 0.9, 0.1, 0.2, 0.3, 0.4)]
    assert handler.seen[0][:2] == ("/score", "Bearer secret")
    assert handler.seen[0] == handler.seen[1]  # the connection stays open


@pytest.mark.parametrize("reply", [(429, b"", 0), (403, b"no", 0), (200, b"<html>", 0), (200, b"{}", 0), (200, b"[]", 1)])
def test_endpoint_errors_are_temporary(endpoint, reply):
    handler, detector = endpoint
    handler.replies += [reply, (200, answer(), 0)]
    frame = np.zeros((72, 128, 3), np.uint8)
    with pytest.raises(DetectorUnavailable) as error:
        detector.detect(frame)
    assert "secret" not in str(error.value)
    assert detector.detect(frame) == []


def test_missing_key_is_refused(monkeypatch):
    monkeypatch.delenv("EDGE_ENDPOINT_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EDGE_ENDPOINT_KEY"):
        open_detector(parse_args([]))


def test_draw_at_the_edges():
    frame = np.zeros((720, 1280, 3), np.uint8)
    draw(frame, [Detection("a", 0.5, 0, 0, 1, 1), Detection("b", 0.9, 0.99, 0.99, 1, 1)])
    assert frame.any()


# ---------- control ----------

class Recorder(Controller):
    def __init__(self):
        self.seen, self.stops, self.fail = [], 0, False

    def decide(self, result):
        self.seen.append(result.sequence)
        if self.fail:
            raise ValueError("broken controller")

    def stop(self):
        self.stops += 1


@pytest.fixture
def control():
    recorder, results = Recorder(), LatestResult()
    loop = ControlLoop(recorder, results, 0.2)
    loop.start()
    yield recorder, results, loop
    loop.close()


def test_control_stops_without_fresh_results(control):
    recorder, results, _ = control
    results.publish(Result(1, time.monotonic()))
    assert wait_for(lambda: recorder.stops == 1, 1)
    time.sleep(0.4)
    assert (recorder.seen, recorder.stops) == ([1], 1)  # only once
    results.publish(Result(2, time.monotonic()))
    assert wait_for(lambda: recorder.seen == [1, 2])


def test_control_ignores_old_results(control):
    recorder, results, _ = control
    results.publish(Result(5, time.monotonic() - 1))  # too old
    results.publish(Result(4, time.monotonic()))  # overtaken by a newer picture
    time.sleep(0.2)
    assert recorder.seen == []


def test_control_survives_a_broken_controller(control):
    recorder, results, _ = control
    recorder.fail = True
    results.publish(Result(1, time.monotonic()))
    assert wait_for(lambda: recorder.stops == 1)
    recorder.fail = False
    results.publish(Result(2, time.monotonic()))
    assert wait_for(lambda: recorder.seen == [1, 2])


def test_control_stops_at_exit(control):
    recorder, _, loop = control
    loop.close()
    assert recorder.stops == 1


# ---------- the whole pipeline ----------

class FakePublisher:
    def __init__(self):
        self.pictures, self.release, self.closed = [], threading.Event(), False
        self.release.set()

    def write(self, picture):
        self.release.wait()
        self.pictures.append(int(picture[0, 0]))
        return True

    def abort(self):
        self.release.set()

    def close(self):
        self.closed = True


class FakeSource:
    """The brightness of the picture grows, it shows the order."""

    def __init__(self):
        self.count = 0

    def read(self):
        time.sleep(0.02)
        self.count += 1
        return np.full((32, 64, 3), min(self.count, 250), np.uint8)

    def close(self):
        pass


class UnevenDetector:
    def __init__(self):
        self.count = 0

    def detect(self, frame):
        self.count += 1
        time.sleep(0.05 if self.count % 3 == 0 else 0.005)
        return [Detection("a", 0.9, 0.4, 0.4, 0.6, 0.6)]


@pytest.fixture
def pipeline():
    args = parse_args(["--width", "64", "--height", "32", "--workers", "3", "--control-max-age", "0.3",
                       "--video-delay", "0.1"])
    item = Pipeline(args, Recorder(), FakeSource(), UnevenDetector(), FakePublisher())
    thread = threading.Thread(target=item.run, daemon=True)
    thread.start()
    yield item
    item.stopping.set()
    thread.join(10)
    assert not thread.is_alive()
    assert item.publisher.closed


def test_pictures_stay_in_order(pipeline):
    assert wait_for(lambda: len(pipeline.publisher.pictures) > 30)
    assert pipeline.publisher.pictures == sorted(pipeline.publisher.pictures)


def test_control_works_while_the_video_output_hangs(pipeline):
    assert wait_for(lambda: pipeline.publisher.pictures)
    pipeline.publisher.release.clear()
    time.sleep(0.5)
    controller = pipeline.control.controller
    before = len(controller.seen)
    time.sleep(0.5)
    assert len(controller.seen) > before + 5
    assert controller.stops == 0


def test_a_failing_detector_ends_the_program():
    class Broken:
        def detect(self, frame):
            raise ValueError("unexpected error")

    args = parse_args(["--width", "64", "--height", "32"])
    controller, publisher = Recorder(), FakePublisher()
    with pytest.raises(ValueError, match="unexpected error"):
        Pipeline(args, controller, FakeSource(), Broken(), publisher).run()
    assert controller.stops == 1 and publisher.closed


def test_video_goes_on_without_the_endpoint(pipeline):
    controller = pipeline.control.controller
    assert wait_for(lambda: controller.seen and pipeline.publisher.pictures)

    def fail(frame):
        raise DetectorUnavailable("HTTP 503")

    working, pipeline.detector.detect = pipeline.detector.detect, fail
    assert wait_for(lambda: controller.stops == 1)  # the motors stop
    before = len(pipeline.publisher.pictures)
    assert wait_for(lambda: len(pipeline.publisher.pictures) > before + 10)  # the video does not
    seen = len(controller.seen)
    pipeline.detector.detect = working
    assert wait_for(lambda: len(controller.seen) > seen)


def test_late_and_missing_answers_do_not_hold_up_the_video(monkeypatch):
    """Every picture goes out in order. The ones without an own answer get the boxes of an earlier one."""
    drawn = []
    monkeypatch.setattr("edge_video.pipeline.draw", lambda frame, found: drawn.append((int(frame[0, 0, 0]), len(found))))

    class Stuck:
        def detect(self, frame):
            number = int(frame[0, 0, 0])
            time.sleep(1 if number == 10 else 0.03)  # number 10 is very late
            if number == 15:
                raise DetectorUnavailable("HTTP 429")
            return [Detection("a", 0.9, 0.4, 0.4, 0.6, 0.6)]

    args = parse_args(["--width", "64", "--height", "32", "--workers", "4", "--fps", "50", "--video-delay", "0.15"])
    publisher = FakePublisher()
    item = Pipeline(args, Recorder(), FakeSource(), Stuck(), publisher)
    thread = threading.Thread(target=item.run, daemon=True)
    thread.start()
    assert wait_for(lambda: len(drawn) >= 40)
    item.stopping.set()
    thread.join(10)
    assert [number for number, _ in drawn[:40]] == list(range(1, 41))
    assert all(count == 1 for _, count in drawn[:40])
    seen = item.control.controller.seen
    assert seen == sorted(seen) and 9 not in seen  # the late answer is too old for the control
