"""Tests without camera, NPU and encoder. Run them in use-cases/common: python -m pytest"""

import ctypes
import threading
import time

import numpy as np
import pytest

from edge_video import v4l2
from edge_video.config import parse_args
from edge_video.control import Controller, ControlLoop, LatestResult, Result
from edge_video.detector import Detection, decode, letterbox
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

def empty_heads(classes=2):
    return [np.full((1, 3, grid, grid, 5 + classes), -10, np.float32) for grid in (80, 40, 20)]


def test_decode_maps_the_box_to_the_picture():
    _, area = letterbox(np.zeros((720, 1280, 3), np.uint8), 640)
    assert area == (0, 140, 640, 360)
    heads = empty_heads()
    # Middle head, stride 16, anchor 62x45: centre (328, 328) and twice the raw size is 62x45 at zero
    heads[1][0, 1, 20, 20] = [0, 0, 0, 0, 4, -10, 4]
    heads[1][0, 1, 20, 21] = [0, 0, 0, 0, 3, -10, 4]  # overlaps with the better one
    found = decode(heads[::-1], area, ["a", "b"], 640, 0.3, 0.5)
    assert len(found) == 1
    assert found[0].label == "b"
    assert found[0].score == pytest.approx(0.982, abs=0.001)
    assert found[0].center == pytest.approx((328 / 640, (328 - 140) / 360), abs=0.001)
    assert found[0].right - found[0].left == pytest.approx(62 / 640, abs=0.001)


def test_decode_without_objects():
    assert decode(empty_heads(), (0, 140, 640, 360), ["a", "b"], 640, 0.3, 0.5) == []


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
    args = parse_args(["--width", "64", "--height", "32", "--workers", "3", "--control-max-age", "0.3"])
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
            raise ValueError("NPU error")

    args = parse_args(["--width", "64", "--height", "32"])
    controller, publisher = Recorder(), FakePublisher()
    with pytest.raises(ValueError, match="NPU error"):
        Pipeline(args, controller, FakeSource(), Broken(), publisher).run()
    assert controller.stops == 1 and publisher.closed
