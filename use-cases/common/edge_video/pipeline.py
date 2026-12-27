"""Connects the parts.

capture (main thread) -> numbered pictures, in order -> output thread: draw, encode, publish
          |-> worker threads: call the endpoint, answers in any order -> LatestResult -> control thread

A picture leaves a fixed time after it was taken (--video-delay). This gives a smooth video in the right order even if
the answers arrive unevenly. A picture without an answer until then gets the boxes of the newest known result.
The control gets each result at once, the video delay doesn't apply to it.
"""

import collections
import logging
import queue
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .control import Controller, ControlLoop, LatestResult, LogController, Result
from .detector import DetectorUnavailable, open_detector
from .source import open_source
from .stream import Publisher, bgr_to_nv12

log = logging.getLogger(__name__)
COLORS = [(0, 200, 0), (0, 140, 255), (255, 120, 0), (200, 0, 200), (0, 220, 220), (60, 60, 230)]


def draw(frame: np.ndarray, detections) -> None:
    height, width = frame.shape[:2]
    thickness = max(1, round(height / 360))
    font_scale = height / 1100
    for item in detections:
        color = COLORS[sum(item.label.encode()) % len(COLORS)]
        x1, y1 = round(item.left * width), round(item.top * height)
        x2, y2 = round(item.right * width), round(item.bottom * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        text = f"{item.label} {item.score:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        base = max(y1, text_height + 8)
        cv2.rectangle(frame, (x1, base - text_height - 8), (x1 + text_width + 6, base), color, -1)
        cv2.putText(frame, text, (x1 + 3, base - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)


class Stats:
    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.counters = collections.Counter()
        self.started, self.cpu = time.monotonic(), time.process_time()

    def add(self, **values):
        with self.lock:
            self.counters.update(values)

    def report(self):
        now = time.monotonic()
        if now - self.started < self.interval:
            return
        with self.lock:
            data, self.counters = self.counters, collections.Counter()
        seconds, cpu = now - self.started, time.process_time()
        log.info("%.1f fps captured, %.1f streamed, %d lost, delay %.0f ms | %.1f fps analysed, answer in %.0f ms, "
                 "pictures without own boxes: %d busy, %d late, %d failed | %.2f CPU cores",
                 data["captured"] / seconds, data["streamed"] / seconds, data["lost"],
                 1000 * data["delay"] / max(1, data["streamed"]), data["analysed"] / seconds,
                 1000 * data["answer_time"] / max(1, data["analysed"]), data["busy"], data["late"], data["failed"],
                 (cpu - self.cpu) / seconds)
        self.started, self.cpu = now, cpu


@dataclass
class Picture:
    sequence: int
    captured_at: float
    data: bytes | np.ndarray
    frame: np.ndarray | None = None
    detections: list | None = None  # None until the answer arrives
    waiting: bool = False  # a worker deals with it

    def decode(self) -> np.ndarray | None:
        if self.frame is None:
            encoded = isinstance(self.data, bytes)
            self.frame = cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_COLOR) if encoded else self.data
        return self.frame


class Pipeline:
    def __init__(self, args, controller: Controller, source=None, detector=None, publisher=None, drawer=None):
        self.args = args
        self.drawer = drawer  # drawer(frame, detections), None is draw()
        self.stopping = threading.Event()
        self.failure = None
        self.results = LatestResult()
        self.stats = Stats(args.stats_interval)
        self.source = source
        self.detector = detector or open_detector(args)
        self.publisher = publisher or Publisher(args)
        self.control = ControlLoop(controller, self.results, args.control_max_age)
        self.detector_error, self.detector_lock = None, threading.Lock()
        self.slots = threading.Semaphore(args.workers)
        # The pictures wait here for their turn, a few more fit in when the output is slow
        self.outputs = queue.Queue(maxsize=int(args.video_delay * args.fps) + 5)
        self.output_thread = threading.Thread(target=self._output, name="output", daemon=True)

    def _fail(self, error):
        if self.failure is None:
            self.failure = error
        self.stopping.set()

    def _analyse(self, picture: Picture):
        try:
            frame = picture.decode()
            if frame is None:
                return
            started = time.monotonic()
            detections = self.detector.detect(frame)
            self.stats.add(analysed=1, answer_time=time.monotonic() - started)
            self._report_detector(None)
            self.results.publish(Result(picture.sequence, picture.captured_at, detections))
            picture.detections = detections
        except DetectorUnavailable as error:
            # The control gets nothing, it stops the actuators if this lasts long
            self.stats.add(failed=1)
            self._report_detector(str(error))
        except Exception as error:
            log.exception("the analysis failed")
            self._fail(error)
        finally:
            picture.waiting = False
            self.slots.release()

    def _report_detector(self, error):
        """Logs only the changes, not every picture. Busy instances are normal, the statistics show them."""
        if error == "HTTP 429":
            return
        with self.detector_lock:
            changed, self.detector_error = error != self.detector_error, error
        if changed and error:
            log.warning("the endpoint does not work: %s", error)
        elif changed:
            log.info("the endpoint works again")

    def _output(self):
        try:
            while (picture := self.outputs.get()) is not None:
                self.stopping.wait(max(0.0, picture.captured_at + self.args.video_delay - time.monotonic()))
                frame = picture.decode()
                if frame is None:
                    log.warning("broken picture from the camera")
                    continue
                late, detections = picture.waiting, picture.detections
                if detections is None:
                    if late:
                        self.stats.add(late=1)
                        frame = frame.copy()  # the worker may still read it
                    last = self.results.recent(self.args.control_max_age)
                    detections = last.detections if last else []
                (self.drawer or draw)(frame, detections)
                if self.publisher.write(bgr_to_nv12(frame)):
                    self.stats.add(streamed=1, delay=time.monotonic() - picture.captured_at)
        except Exception as error:
            if not self.stopping.is_set():
                log.exception("the video output failed")
                self._fail(error)

    def _submit(self, pool, sequence, data):
        picture = Picture(sequence, time.monotonic(), data)
        self.stats.add(captured=1)
        # More parallel requests than instances would only be refused
        if self.slots.acquire(blocking=False):
            picture.waiting = True
            pool.submit(self._analyse, picture)
        else:
            self.stats.add(busy=1)
        try:
            self.outputs.put_nowait(picture)
        except queue.Full:  # the output hangs; the analysis still runs for the control
            self.stats.add(lost=1)

    def _next_picture(self, first: bool):
        """None if the source is not available now. A camera that was never there is an error."""
        if self.source is None:
            try:
                self.source = open_source(self.args)
            except (OSError, RuntimeError) as error:
                if first:
                    raise
                log.warning("the source is not available: %s", error)
                self.stopping.wait(2)
                return None
        data = self.source.read()
        if data is None:
            log.warning("no picture from the source, reopening it")
            self.source.close()
            self.source = None
            self.stopping.wait(1)
        return data

    def run(self):
        self.control.start()
        self.output_thread.start()
        pool = ThreadPoolExecutor(self.args.workers, thread_name_prefix="worker")
        sequence = 0
        try:
            while not self.stopping.is_set():
                data = self._next_picture(first=sequence == 0)
                if data is not None:
                    self._submit(pool, sequence, data)
                    sequence += 1
                self.stats.report()
        finally:
            self.stopping.set()
            self.control.close()  # first the actuators
            if self.source:
                self.source.close()
            pool.shutdown()
            self._close_output()
        if self.failure:
            raise self.failure

    def _close_output(self):
        try:
            self.outputs.put(None, timeout=2)
        except queue.Full:
            pass
        self.output_thread.join(3)
        if self.output_thread.is_alive():
            self.publisher.abort()
            self.output_thread.join(3)
        self.publisher.close()


def run(args, controller: Controller | None = None, drawer=None) -> None:
    """Entry point of the use cases: run(parse_args(), MyController())."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s: %(message)s")
    pipeline = Pipeline(args, controller or LogController(), drawer=drawer)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: pipeline.stopping.set())
    pipeline.run()
