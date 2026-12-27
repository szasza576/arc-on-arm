"""Encodes the pictures to H.264 and publishes them to an RTSP server (MediaMTX) with FFmpeg."""

import logging
import re
import subprocess
import time

import cv2
import numpy as np

from .v4l2 import H264Encoder

log = logging.getLogger(__name__)
RETRY_SECONDS = 2
NAL = re.compile(b"\x00?\x00\x00\x01(.)", re.DOTALL)


def bgr_to_nv12(frame: np.ndarray) -> np.ndarray:
    height = frame.shape[0]
    planar = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
    nv12 = np.empty_like(planar)
    nv12[:height] = planar[:height]
    # The U and V planes become pairs
    nv12[height:].reshape(-1, 2)[:] = planar[height:].reshape(2, -1).T
    return nv12


class HeaderRepeater:
    """The encoder writes the stream header (SPS, PPS) only once, but a new viewer needs it before a keyframe."""

    def __init__(self):
        self.header = b""

    def process(self, data: bytes) -> tuple[bytes, bool]:
        """Returns the data with header and whether it is a keyframe."""
        units = [(match.start(), match[1][0] & 31) for match in NAL.finditer(data)]
        types = [kind for _, kind in units]
        if 5 not in types:
            return data, False
        if 7 not in types:
            return self.header + data, True
        # The header is everything before the first slice (type 1..5)
        self.header = data[:next(start for start, kind in units if 1 <= kind <= 5)]
        return data, True


class Publisher:
    """Sends the video through an FFmpeg process, and starts a new one if the RTSP server was not available."""

    def __init__(self, args):
        self.args = args
        self.process = None
        self.retry_at = 0.0
        self.headers = HeaderRepeater()
        self.encoder = None
        if args.encoder == "hardware":
            self.encoder = H264Encoder(args.encoder_device, args.width, args.height, args.fps, args.bitrate)

    def command(self) -> list[str]:
        args = self.args
        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats",
                   "-use_wallclock_as_timestamps", "1", "-fflags", "nobuffer"]
        if args.encoder == "hardware":
            command += ["-probesize", "500000", "-analyzeduration", "0", "-f", "h264", "-framerate", str(args.fps),
                        "-i", "pipe:0", "-c:v", "copy"]
        else:
            command += ["-f", "rawvideo", "-pix_fmt", "nv12", "-video_size", f"{args.width}x{args.height}",
                        "-framerate", str(args.fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "ultrafast",
                        "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-b:v", str(args.bitrate),
                        "-g", str(max(1, round(args.fps)))]
        return command + ["-f", "rtsp", "-rtsp_transport", "tcp", args.url]

    def write(self, nv12: np.ndarray) -> bool:
        """Returns whether the picture was sent."""
        data, can_start = self.headers.process(self.encoder.encode(nv12)) if self.encoder else (nv12, True)
        if self.process and self.process.poll() is not None:
            self._failed(f"FFmpeg exited with code {self.process.returncode}")
        if not self.process:
            if not can_start or time.monotonic() < self.retry_at:
                return False
            self.process = subprocess.Popen(self.command(), stdin=subprocess.PIPE, bufsize=0)
        try:
            view = memoryview(data).cast("B")
            while view:
                view = view[self.process.stdin.write(view):]
        except (BrokenPipeError, ConnectionResetError):
            self._failed("FFmpeg closed the connection")
            return False
        return True

    def _failed(self, reason):
        log.warning("publishing to %s failed (%s), next try in %d s", self.args.url, reason, RETRY_SECONDS)
        self._stop()
        self.retry_at = time.monotonic() + RETRY_SECONDS

    def abort(self):
        """Releases a write() that hangs in another thread."""
        if self.process:
            self.process.kill()

    def _stop(self):
        process, self.process = self.process, None
        if not process:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def close(self):
        self._stop()
        if self.encoder:
            self.encoder.close()
