"""The LEGO conveyor belt on the Raspberry Pi Build HAT: two speed controlled motors on port A and B, facing each other.

Drivers: "buildhat" is the real HAT, "fake" only records the commands (tests, development), "none" is no belt at all.
"""

import logging
import threading

log = logging.getLogger(__name__)


class FakeMotors:
    """Stands for buildhat.MotorPair and remembers the commands."""

    def __init__(self):
        self.calls = []

    def start(self, speed_a, speed_b):
        self.calls.append(("start", speed_a, speed_b))

    def stop(self):
        self.calls.append(("stop",))


def clamp(speed) -> int:
    try:
        return max(-100, min(100, int(speed)))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"the speed is not a number: {speed!r}") from None


class Belt:
    """States: off (no belt), connecting, stopped, running, error. All methods can be called from any thread."""

    def __init__(self, driver: str = "buildhat", serial: str = "/dev/legohat-serial", speed: int = 30):
        self.default_speed = self.speed = clamp(speed)
        self.state, self.error = "connecting", None
        self.motors = None
        self.lock = threading.Lock()
        if driver == "none":
            self.state = "off"
        elif driver == "fake":
            self.motors, self.state = FakeMotors(), "stopped"
        elif driver == "buildhat":
            # It can take several seconds, the HAT may need its firmware first
            threading.Thread(target=self._connect, args=(serial,), name="belt", daemon=True).start()
        else:
            raise ValueError(f"unknown belt driver: {driver}")

    def _connect(self, serial):
        try:
            import buildhat

            buildhat.Hat(device=serial)
            motors = buildhat.MotorPair("A", "B")
            motors.stop()  # a known state
            with self.lock:
                self.motors, self.state = motors, "stopped"
            log.info("the belt is ready")
        except Exception as error:
            with self.lock:
                self._fail(error)

    def _fail(self, error):
        self.state, self.error = "error", f"{type(error).__name__}: {error}"
        log.error("the belt does not work: %s", self.error)

    def start(self, speed=None) -> dict:
        """A turns with +speed and B with -speed, the sign of the speed is the direction. None is the default speed."""
        speed = self.default_speed if speed is None else clamp(speed)
        with self.lock:
            if self.state not in ("stopped", "running"):
                raise RuntimeError(f"the belt is not ready: {self.error or self.state}")
            try:
                self.motors.start(speed, -speed)
            except Exception as error:
                self._fail(error)
                raise RuntimeError(self.error) from error
            self.speed, self.state = speed, "running"
        return self.status()

    def stop(self) -> dict:
        """Both motors coast. It is tried after an error too."""
        with self.lock:
            if self.motors:
                try:
                    self.motors.stop()
                    if self.state == "running":
                        self.state = "stopped"
                except Exception as error:
                    self._fail(error)
        return self.status()

    def status(self) -> dict:
        return {"state": self.state, "speed": self.speed, "error": self.error}

    def close(self) -> None:
        self.stop()
