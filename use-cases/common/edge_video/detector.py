"""Calls the scoring endpoint of Azure ML (azureml/scoring_arm_yolov5_qnn.py) over its REST API."""

import base64
import http.client
import json
import os
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit

import cv2
import numpy as np

KEY_VARIABLE = "EDGE_ENDPOINT_KEY"
JPEG_QUALITY = 90


@dataclass(frozen=True)
class Detection:
    """The edges are relative to the picture (0..1)."""

    label: str
    score: float
    left: float
    top: float
    right: float
    bottom: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.left + self.right) / 2, (self.top + self.bottom) / 2


class DetectorUnavailable(Exception):
    """There is no answer for this picture, the next one can be successful."""


def build_request(frame: np.ndarray, size: int) -> bytes:
    """The model works with small pictures, hence there is no use to send the full resolution."""
    height, width = frame.shape[:2]
    scale = min(1.0, size / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
    return json.dumps({"input_data": {"data": [base64.b64encode(jpeg).decode()]}}).encode()


def parse_response(body: bytes, confidence: float, iou: float) -> list[Detection]:
    found = []
    for item in json.loads(body)[0]["boxes"]:
        box = item["box"]
        if item["score"] >= confidence:
            found.append(Detection(item["label"], float(item["score"]), float(box["topX"]), float(box["topY"]),
                                   float(box["bottomX"]), float(box["bottomY"])))
    if not iou or not found:
        return found
    # The endpoint has its own, less strict overlap limit
    boxes = [[item.left, item.top, item.right - item.left, item.bottom - item.top] for item in found]
    kept = cv2.dnn.NMSBoxes(boxes, [item.score for item in found], confidence, iou)
    return [found[i] for i in np.array(kept, dtype=int).flatten()]


class NoDetector:
    def detect(self, frame):
        return []


class EndpointDetector:
    """detect() can be called from several threads at once, each one keeps its own connection open."""

    def __init__(self, url: str, key: str, timeout: float, size: int, confidence: float, iou: float):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise RuntimeError(f"wrong endpoint address: {url}")
        if not key:
            raise RuntimeError(f"the key of the endpoint is missing, set {KEY_VARIABLE}")
        self.connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.address = (parts.hostname, parts.port)
        self.path = parts.path or "/"
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        self.timeout, self.size, self.confidence, self.iou = timeout, size, confidence, iou
        self.local = threading.local()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        status, body = self._post(build_request(frame, self.size))
        if status != 200:
            # 429: all instances are busy, 403: wrong key
            raise DetectorUnavailable(f"HTTP {status}")
        try:
            return parse_response(body, self.confidence, self.iou)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise DetectorUnavailable(f"unexpected answer: {error!r}") from error

    def _post(self, body: bytes) -> tuple[int, bytes]:
        connection = getattr(self.local, "connection", None)
        if connection is None:
            connection = self.local.connection = self.connection_type(*self.address, timeout=self.timeout)
        try:
            # It connects again by itself if the server closed the connection after the last answer
            connection.request("POST", self.path, body, self.headers)
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise DetectorUnavailable(f"{type(error).__name__}: {error}") from error


def open_detector(args):
    if args.detector == "none":
        return NoDetector()
    # The key is not a command line option, because those are visible in the process list
    return EndpointDetector(args.endpoint_url, os.getenv(KEY_VARIABLE, ""), args.endpoint_timeout, args.endpoint_size,
                            args.confidence, args.iou)
