"""Scoring script of the anomaly heatmap model on the Qualcomm NPU (QNN Execution Provider).

The answer keeps the YOLOv5 format of azureml/scoring_arm_yolov5_qnn.py, so the common edge client reads it:
[{"boxes": [{"box": {"topX", "topY", "bottomX", "bottomY"}, "label": "defect", "score"}], "anomaly_score", "timings"}]
"""

import base64
import json
import os
import time

import cv2
import numpy as np
from azureml.contrib.services.aml_request import rawhttp
from azureml.contrib.services.aml_response import AMLResponse

model = None
settings = None
stats = {"count": 0, "inference": 0.0, "total": 0.0}


def find_settings(model_dir: str) -> str:
    """settings.json in the model folder or in its single subfolder."""
    if not os.path.exists(os.path.join(model_dir, "settings.json")):
        model_dir = os.path.join(model_dir, os.listdir(model_dir)[0])
    return os.path.join(model_dir, "settings.json")


def preprocess(image: np.ndarray, model_settings: dict) -> np.ndarray:
    """BGR picture -> [1, 3, H, W] RGB 0..1, the same as convert_qnn.py with resize=stretch, scale=unit."""
    height, width = model_settings["input"]["shape"][2:]
    rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_AREA)
    return (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]


def postprocess(anomaly_map: np.ndarray, model_settings: dict) -> dict:
    """SPEC.md 8.3: blur, normalise (0.5 = decision value), regions of the normalised map >= 0.5."""
    a = model_settings["anomaly"]
    m = cv2.GaussianBlur(anomaly_map.reshape(anomaly_map.shape[-2:]).astype(np.float32), (0, 0), a["blur_sigma"])
    n = np.clip(0.5 * (m - a["low"]) / (a["threshold"] - a["low"]), 0, 1)
    h, w = n.shape
    count, labels, regions, _ = cv2.connectedComponentsWithStats((n >= 0.5).astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in regions[i])
        if area >= a["min_area"] * h * w:
            boxes.append({"box": {"topX": x / w, "topY": y / h, "bottomX": (x + bw) / w, "bottomY": (y + bh) / h},
                          "label": "defect", "score": float(n[labels == i].max())})
    boxes.sort(key=lambda b: -b["score"])
    return {"boxes": boxes[:a["max_regions"]], "anomaly_score": float(n.max())}


def load_model(model_path: str):
    import onnxruntime
    import onnxruntime_qnn

    onnxruntime.register_execution_provider_library(onnxruntime_qnn.get_ep_name(), onnxruntime_qnn.get_library_path())
    devices = [d for d in onnxruntime.get_ep_devices() if d.ep_name == onnxruntime_qnn.get_ep_name()]
    if not devices:
        raise RuntimeError("Qualcomm NPU not found. Is the pod running with an NPU instance type?")
    # The whole model has to run on the NPU, a silent fallback to the CPU would be very slow
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(devices, {
        "backend_path": onnxruntime_qnn.get_qnn_htp_path(),
        "htp_performance_mode": "burst",
        "htp_graph_finalization_optimization_mode": "3",
    })
    return onnxruntime.InferenceSession(model_path, sess_options=options)


def init():
    global model, settings
    settings_path = find_settings(os.environ["AZUREML_MODEL_DIR"])
    with open(settings_path) as file:
        settings = json.load(file)
    model = load_model(os.path.join(os.path.dirname(settings_path), settings["qnn"]["model_file"]))
    print("Model loaded to the NPU")


def inference(body: bytes) -> dict:
    started = time.time()
    data = json.loads(body)["input_data"]["data"][0]
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data, validate=True), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid image")
    x = preprocess(image, settings)
    inference_started = time.time()
    anomaly_map = model.run(None, {model.get_inputs()[0].name: x})[0]
    inference_ms = (time.time() - inference_started) * 1000
    result = postprocess(anomaly_map, settings)
    result["timings"] = {"inference_ms": inference_ms, "total_ms": (time.time() - started) * 1000}

    stats["count"] += 1
    stats["inference"] += inference_ms
    stats["total"] += result["timings"]["total_ms"]
    if stats["count"] % 100 == 0:
        print(f"{stats['count']} requests, average inference {stats['inference'] / 100:.1f} ms, "
              f"total {stats['total'] / 100:.1f} ms")
        stats["inference"] = stats["total"] = 0.0
    return result


@rawhttp
def run(request):
    if request.method == "GET":
        return AMLResponse(json.dumps({"status": "ok"}), 200)
    try:
        return AMLResponse(json.dumps([inference(request.get_data())]), 200)
    except (ValueError, KeyError, IndexError, TypeError, cv2.error) as error:
        return AMLResponse(json.dumps({"error": str(error)}), 400)
