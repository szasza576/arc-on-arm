"""Control branch: decides from the newest detections, in its own thread, independently of the video output."""

import logging
import threading
import time
from dataclasses import dataclass, field

from .detector import Detection

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Result:
    sequence: int
    captured_at: float  # time.monotonic()
    detections: list[Detection] = field(default_factory=list)


class LatestResult:
    """Holds only the newest result: the control never works through a backlog of old pictures."""

    def __init__(self):
        self._condition = threading.Condition()
        self._result = None

    def publish(self, result: Result) -> None:
        with self._condition:
            # The workers run in parallel, an older picture can be ready later
            if self._result is None or result.sequence > self._result.sequence:
                self._result = result
                self._condition.notify_all()

    def recent(self, max_age: float) -> Result | None:
        with self._condition:
            result = self._result
        return result if result and time.monotonic() - result.captured_at <= max_age else None

    def wait_newer(self, sequence: int, timeout: float) -> Result | None:
        with self._condition:
            found = self._condition.wait_for(lambda: self._result and self._result.sequence > sequence, timeout)
            return self._result if found else None


class Controller:
    """Base class of the use cases, e.g. for LEGO motors. Both methods are called from the control thread."""

    def decide(self, result: Result) -> None:
        """Called with the newest result. It shall return quickly, stop() can't be called while it runs."""

    def stop(self) -> None:
        """Bring the actuators to a safe state. Called if there is no fresh result, on an error and at the exit."""


class LogController(Controller):
    """Placeholder until the first use case: logs when the number of the objects changes."""

    def __init__(self):
        self.count = None

    def decide(self, result):
        if len(result.detections) != self.count:
            self.count = len(result.detections)
            log.info("%d object(s) on the picture", self.count)

    def stop(self):
        self.count = None
        log.info("stop")


class ControlLoop(threading.Thread):
    def __init__(self, controller: Controller, results: LatestResult, max_age: float):
        super().__init__(name="control", daemon=True)
        self.controller, self.results, self.max_age = controller, results, max_age
        self.stopping = threading.Event()
        self.active = False  # the actuators may be moving

    def run(self):
        sequence, deadline = -1, 0.0
        while not self.stopping.is_set():
            # Short waits, so that neither the exit nor the safety stop is delayed
            wait = min(0.1, max(0.0, deadline - time.monotonic())) if self.active else 0.1
            result = self.results.wait_newer(sequence, wait)
            if result:
                sequence = result.sequence
                if time.monotonic() - result.captured_at <= self.max_age:
                    deadline = result.captured_at + self.max_age
                    self.active = True
                    try:
                        self.controller.decide(result)
                    except Exception:
                        log.exception("the controller failed")
                        self._stop_controller()
            if self.active and time.monotonic() >= deadline:
                log.warning("no fresh result for %.1f s", self.max_age)
                self._stop_controller()
        self._stop_controller()

    def _stop_controller(self):
        try:
            self.controller.stop()
            self.active = False
        except Exception:
            log.exception("the controller could not stop")
            self.stopping.wait(0.1)  # still active, the loop tries it again

    def close(self):
        self.stopping.set()
        self.join(5)
