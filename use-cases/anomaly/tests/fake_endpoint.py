"""Stands for the Azure ML endpoint: the strongly red areas of the picture are the defects.

Run it for a test without Azure: python tests/fake_endpoint.py 8000
"""

import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def find_red(jpeg: bytes) -> list[dict]:
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    height, width = frame.shape[:2]
    blue, green, red = cv2.split(frame)
    mask = ((red > 150) & (green < 80) & (blue < 80)).astype(np.uint8)
    boxes = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if area >= 20:
            box = {"topX": x / width, "topY": y / height, "bottomX": (x + w) / width, "bottomY": (y + h) / height}
            boxes.append({"box": box, "label": "defect", "score": 0.9})
    return boxes


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        boxes = find_red(base64.b64decode(request["input_data"]["data"][0]))
        body = json.dumps([{"boxes": boxes, "anomaly_score": 0.9 if boxes else 0.1}]).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def serve(port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


if __name__ == "__main__":
    serve(int(sys.argv[1])).serve_forever()
