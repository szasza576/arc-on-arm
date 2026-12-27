"""YOLOv5 on the NPU. Same model and decoding as azureml/scoring_arm_yolov5_qnn.py, without HTTP and AzureML."""

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

# Standard YOLOv5 anchors (w, h) for the strides 8, 16 and 32
ANCHORS = np.array([
    [[10, 13], [16, 30], [33, 23]],
    [[30, 61], [62, 45], [59, 119]],
    [[116, 90], [156, 198], [373, 326]],
], dtype=np.float32)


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


def letterbox(frame: np.ndarray, size: int):
    """Resize with the original aspect ratio and fill the rest with gray."""
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    picture = np.full((size, size, 3), 114, np.uint8)
    picture[top:top + new_height, left:left + new_width] = cv2.resize(frame, (new_width, new_height))
    return picture, (left, top, new_width, new_height)


def decode(heads, area, labels, size: int, confidence: float, iou: float) -> list[Detection]:
    """Each head is [1, 3, grid, grid, 5 + classes] of raw model output."""
    candidates = []
    threshold = np.log(confidence / (1 - confidence))
    for head, anchors in zip(sorted(heads, key=lambda h: -h.shape[2]), ANCHORS):
        stride = size / head.shape[2]
        # Only the promising cells are decoded, it saves CPU time
        anchor, row, column = np.nonzero(head[0, ..., 4] >= threshold)
        values = 1 / (1 + np.exp(-head[0, anchor, row, column]))
        xy = (values[:, 0:2] * 2 - 0.5 + np.stack([column, row], axis=1)) * stride
        wh = (values[:, 2:4] * 2) ** 2 * anchors[anchor]
        candidates.append(np.concatenate([xy - wh / 2, wh, values[:, 4:]], axis=1))
    found = np.concatenate(candidates)
    found = found[found[:, 5:].max(axis=1) >= confidence]

    # Overlapping boxes are dropped regardless of their class, like in the scoring script
    kept = cv2.dnn.NMSBoxes(found[:, :4].tolist(), found[:, 4].tolist(), confidence, iou) if len(found) else []
    left, top, width, height = area
    detections = []
    for i in np.array(kept, dtype=int).flatten():
        x, y, w, h = found[i, :4]
        x1, x2 = np.clip([(x - left) / width, (x + w - left) / width], 0, 1)
        y1, y2 = np.clip([(y - top) / height, (y + h - top) / height], 0, 1)
        label = labels[int(found[i, 5:].argmax())]
        detections.append(Detection(label, float(found[i, 4]), float(x1), float(y1), float(x2), float(y2)))
    return detections


class NoDetector:
    def detect(self, frame):
        return []


class YoloDetector:
    """detect() can be called from several threads at once."""

    def __init__(self, model_dir: str, backend: str, confidence: float = 0, iou: float = 0):
        with open(os.path.join(model_dir, "settings.json")) as file:
            settings = json.load(file)
        with open(os.path.join(model_dir, "labels.json")) as file:
            self.labels = json.load(file)
        self.size = settings["img_size"]
        self.confidence = confidence or settings["box_score_thresh"]
        self.iou = iou or settings["nms_iou_thresh"]
        self.session = self._load(os.path.join(model_dir, "model.qdq.onnx"), backend)
        self.input = self.session.get_inputs()[0].name

    @staticmethod
    def _load(path, backend):
        import onnxruntime as ort

        if backend == "cpu":
            return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        import onnxruntime_qnn as qnn

        ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
        devices = [d for d in ort.get_ep_devices() if d.ep_name == qnn.get_ep_name()]
        if not devices:
            raise RuntimeError("Qualcomm NPU not found")
        # The whole model has to run on the NPU, a silent fallback to the CPU would be very slow
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices(devices, {
            "backend_path": qnn.get_qnn_htp_path(),
            "htp_performance_mode": "burst",
            "htp_graph_finalization_optimization_mode": "3",
        })
        return ort.InferenceSession(path, sess_options=options)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        picture, area = letterbox(frame, self.size)
        # Channel first, RGB values between 0 and 255
        tensor = picture[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32, order="C")
        heads = self.session.run(None, {self.input: tensor})
        return decode(heads, area, self.labels, self.size, self.confidence, self.iou)


def open_detector(args):
    if args.detector == "none":
        return NoDetector()
    return YoloDetector(args.model_dir, args.detector, args.confidence, args.iou)
