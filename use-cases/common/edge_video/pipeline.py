"""Connects the parts.

capture (main thread) -> worker threads: decode, NPU, draw -> output thread: encode, publish
                                   |-> LatestResult -> control thread
Every stage drops pictures instead of queueing them, so the delay stays low when something is slow.
"""

import collections
import logging
import queue
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .control import Controller, ControlLoop, LatestResult, LogController, Result
from .detector import open_detector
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
        log.info("%.1f fps captured, %.1f analysed, %.1f streamed, %d dropped, analysis %.0f ms, "
                 "delay to the stream %.0f ms, %.2f CPU cores",
                 data["captured"] / seconds, data["analysed"] / seconds, data["streamed"] / seconds, data["dropped"],
                 1000 * data["analysis_time"] / max(1, data["analysed"]),
                 1000 * data["delay"] / max(1, data["streamed"]), (cpu - self.cpu) / seconds)
        self.started, self.cpu = now, cpu


class Pipeline:
    def __init__(self, args, controller: Controller, source=None, detector=None, publisher=None):
        self.args = args
        self.stopping = threading.Event()
        self.failure = None
        self.results = LatestResult()
        self.stats = Stats(args.stats_interval)
        self.source = source
        self.detector = detector or open_detector(args)
        self.publisher = publisher or Publisher(args)
        self.control = ControlLoop(controller, self.results, args.control_max_age)
        self.slots = threading.Semaphore(args.workers)
        # The futures keep the order of the pictures, whichever worker is ready first
        self.outputs = queue.Queue(maxsize=args.workers + 2)
        self.output_thread = threading.Thread(target=self._output, name="output", daemon=True)

    def _fail(self, error):
        if self.failure is None:
            self.failure = error
        self.stopping.set()

    def _analyse(self, sequence, captured_at, data):
        try:
            started = time.monotonic()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if isinstance(data, bytes) else data
            if frame is None:
                log.warning("broken picture from the camera")
                return None
            detections = self.detector.detect(frame)
            self.results.publish(Result(sequence, captured_at, detections))
            draw(frame, detections)
            picture = bgr_to_nv12(frame)
            self.stats.add(analysed=1, analysis_time=time.monotonic() - started)
            return picture
        except Exception as error:
            log.exception("the analysis failed")
            self._fail(error)
            return None
        finally:
            self.slots.release()

    def _output(self):
        try:
            while True:
                item = self.outputs.get()
                if item is None:
                    return
                captured_at, future = item
                picture = future.result()
                if picture is not None and self.publisher.write(picture):
                    self.stats.add(streamed=1, delay=time.monotonic() - captured_at)
        except Exception as error:
            if not self.stopping.is_set():
                log.exception("the video output failed")
                self._fail(error)

    def _submit(self, pool, sequence, data):
        captured_at = time.monotonic()
        self.stats.add(captured=1)
        if not self.slots.acquire(blocking=False):
            self.stats.add(dropped=1)
            return
        future = pool.submit(self._analyse, sequence, captured_at, data)
        try:
            self.outputs.put_nowait((captured_at, future))
        except queue.Full:  # the output hangs; the analysis still runs for the control
            self.stats.add(dropped=1)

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


def run(args, controller: Controller | None = None) -> None:
    """Entry point of the use cases: run(parse_args(), MyController())."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s: %(message)s")
    pipeline = Pipeline(args, controller or LogController())
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: pipeline.stopping.set())
    pipeline.run()
