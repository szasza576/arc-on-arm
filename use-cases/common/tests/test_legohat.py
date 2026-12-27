"""Tests of the belt without a Build HAT."""

import sys
import threading
import time
import types

import pytest

from legohat import Belt


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


@pytest.mark.parametrize("speed, a, b", [(None, 30, -30), (-40, -40, 40), (500, 100, -100), ("-500", -100, 100),
                                         (0, 0, 0)])
def test_the_motors_turn_against_each_other(speed, a, b):
    belt = Belt("fake", speed=30)
    assert belt.start(speed) == {"state": "running", "speed": a, "error": None}
    assert belt.motors.calls == [("start", a, b)]


@pytest.mark.parametrize("speed", ["x", [], {}, float("nan"), float("inf")])
def test_a_wrong_speed_sends_nothing(speed):
    belt = Belt("fake")
    with pytest.raises(ValueError):
        belt.start(speed)
    assert belt.motors.calls == [] and belt.status()["state"] == "stopped"


def test_stop_and_close():
    belt = Belt("fake")
    belt.start()
    assert belt.stop()["state"] == "stopped"
    belt.start()
    belt.close()
    belt.close()
    assert belt.motors.calls[-2:] == [("stop",), ("stop",)]
    assert belt.status()["state"] == "stopped"


def test_no_belt():
    belt = Belt("none")
    assert belt.stop()["state"] == "off"
    with pytest.raises(RuntimeError):
        belt.start()
    belt.close()


def stub_buildhat(monkeypatch, connect):
    calls = []

    class Motors:
        def __init__(self, a, b):
            calls.append(("motors", a, b))

        def start(self, speed_a, speed_b):
            calls.append(("start", speed_a, speed_b))

        def stop(self):
            calls.append(("stop",))

    def hat(device):
        calls.append(("hat", device))
        connect()

    monkeypatch.setitem(sys.modules, "buildhat", types.SimpleNamespace(Hat=hat, MotorPair=Motors))
    return calls


def test_buildhat_connects_in_the_background(monkeypatch):
    ready = threading.Event()
    calls = stub_buildhat(monkeypatch, ready.wait)
    belt = Belt("buildhat", "/dev/some-serial")
    assert belt.status()["state"] == "connecting"
    with pytest.raises(RuntimeError):
        belt.start()
    ready.set()
    assert wait_for(lambda: belt.status()["state"] == "stopped")
    assert calls == [("hat", "/dev/some-serial"), ("motors", "A", "B"), ("stop",)]
    belt.start()
    belt.close()
    assert calls[-2:] == [("start", 30, -30), ("stop",)]


def test_buildhat_error(monkeypatch):
    def fail():
        raise OSError("no HAT here")

    stub_buildhat(monkeypatch, fail)
    belt = Belt("buildhat")
    assert wait_for(lambda: belt.status()["state"] == "error")
    assert "no HAT here" in belt.status()["error"]
    with pytest.raises(RuntimeError, match="no HAT here"):
        belt.start()
    belt.close()


def test_an_error_while_running(monkeypatch):
    belt = Belt("fake")

    def fail(*_):
        raise OSError("unplugged")

    monkeypatch.setattr(belt.motors, "start", fail)
    with pytest.raises(RuntimeError, match="unplugged"):
        belt.start()
    assert belt.stop()["state"] == "error"
    assert belt.motors.calls == [("stop",)]
