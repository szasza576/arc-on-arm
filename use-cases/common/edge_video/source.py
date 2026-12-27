"""Picture sources. read() returns a JPEG (bytes) or a BGR picture; the JPEG is decoded later, in the worker threads."""

import logging
import os
import time

import cv2
import numpy as np

from . import v4l2

log = logging.getLogger(__name__)


class RateLimiter:
    """Drops frames evenly, e.g. every sixth one to get 25 fps from a 30 fps camera."""

    def __init__(self, fps: float, source_fps: float):
        self.interval = 1 / fps
        self.tolerance = 0.5 / source_fps
        self.due = None

    def accept(self, now: float) -> bool:
        if self.due is None or now - self.due > 1:  # first frame, or the camera was stuck
            self.due = now
        if now < self.due - self.tolerance:
            return False
        self.due += self.interval
        return True


def choose_rate(rates: list[float], fps: float) -> float:
    """The slowest camera mode that is fast enough, otherwise the fastest one."""
    return min((rate for rate in rates if rate >= fps - 0.01), default=max(rates))


class Camera:
    def __init__(self, args):
        rates = v4l2.frame_rates(args.source, args.width, args.height, "MJPG")
        if not rates:
            raise RuntimeError(f"{args.source} has no {args.width}x{args.height} MJPEG mode")
        self.fps = choose_rate(rates, args.fps)
        if self.fps < args.fps - 0.01:
            log.warning("the camera gives only %.1f fps at this resolution", self.fps)
        self.limiter = RateLimiter(args.fps, self.fps)

        self.capture = cv2.VideoCapture(args.source, cv2.CAP_V4L2)
        if not self.capture.isOpened():
            raise RuntimeError(f"can't open the camera {args.source}")
        for prop, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG")),
                            (cv2.CAP_PROP_FRAME_WIDTH, args.width), (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
                            (cv2.CAP_PROP_FPS, self.fps), (cv2.CAP_PROP_CONVERT_RGB, 0)):
            self.capture.set(prop, value)
        self._configure(args)
        log.info("camera %s: %dx%d, %.1f fps, output %.1f fps", args.source, args.width, args.height, self.fps,
                 min(self.fps, args.fps))

    @staticmethod
    def _configure(args):
        # With the dynamic frame rate the automatic exposure halves the frame rate in the dark
        controls = [("dynamic frame rate", v4l2.EXPOSURE_DYNAMIC_FRAMERATE, 0),
                    ("power line frequency", v4l2.POWER_LINE, {0: 0, 50: 1, 60: 2}[args.power_line])]
        if args.exposure_ms:
            controls += [("exposure mode", v4l2.EXPOSURE_AUTO, 1),
                         ("exposure time", v4l2.EXPOSURE_ABSOLUTE, max(1, round(args.exposure_ms * 10)))]
            if args.gain >= 0:
                controls.append(("gain", v4l2.GAIN, args.gain))
        else:
            controls.append(("exposure mode", v4l2.EXPOSURE_AUTO, 3))
        fd = os.open(args.source, os.O_RDWR)
        try:
            for name, control, value in controls:
                try:
                    v4l2.set_control(fd, control, value)
                except OSError as error:
                    log.warning("the camera refused the setting '%s': %s", name, error)
        finally:
            os.close(fd)

    def read(self):
        """The next wanted frame, None if the camera has to be reopened."""
        while True:
            ok, data = self.capture.read()
            if not ok:
                return None
            if self.limiter.accept(time.monotonic()):
                return data.tobytes()

    def close(self):
        self.capture.release()


class FileSource:
    """A picture or a video in an endless loop, or a generated picture. For development without a camera."""

    def __init__(self, args):
        self.size = (args.width, args.height)
        self.interval = 1 / args.fps
        self.due = time.monotonic()
        self.count = 0
        self.capture = None
        if args.source == "test":
            self.picture = np.full((args.height, args.width, 3), 96, np.uint8)
            return
        if not os.path.isfile(args.source):
            raise RuntimeError(f"there is no such file: {args.source}")
        self.picture = cv2.imread(args.source)
        if self.picture is None:
            self.capture = cv2.VideoCapture(args.source)
            if not self.capture.isOpened():
                raise RuntimeError(f"can't open {args.source}")

    def read(self):
        self.due = max(self.due + self.interval, time.monotonic() - 1)
        time.sleep(max(0.0, self.due - time.monotonic()))
        self.count += 1
        if self.capture is None:
            frame = cv2.resize(self.picture, self.size)
            x = self.count * 8 % self.size[0]  # moving line, shows that the stream is alive
            cv2.line(frame, (x, 0), (x, 20), (255, 255, 255), 4)
            return frame
        ok, frame = self.capture.read()
        if not ok:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        return cv2.resize(frame, self.size) if ok else None

    def close(self):
        if self.capture is not None:
            self.capture.release()


def open_source(args):
    return Camera(args) if args.source.startswith("/dev/") else FileSource(args)
