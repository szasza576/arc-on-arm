import base64
import json

import cv2
import numpy as np

import convert_qnn
import score_anomaly_qnn as scoring
from edge_video.detector import parse_response

SETTINGS = {
    "task": "anomaly",
    "input": {"shape": [1, 3, 64, 64], "color": "RGB", "resize": "stretch", "scale": "unit"},
    "anomaly": {"low": 0.0, "threshold": 1.0, "blur_sigma": 2.0, "min_area": 0.0004, "max_regions": 10},
}


class FakeModel:
    """CPU stand-in: returns the given map."""

    def __init__(self, anomaly_map):
        self.anomaly_map = anomaly_map

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})()]

    def run(self, _outputs, feeds):
        assert feeds["input"].shape == (1, 3, 64, 64)
        return [self.anomaly_map]


class Request:
    def __init__(self, method, body=b""):
        self.method, self.body = method, body

    def get_data(self):
        return self.body


def request_body(image):
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    return json.dumps({"input_data": {"data": [base64.b64encode(jpeg).decode()]}}).encode()


def score(monkeypatch, anomaly_map, body):
    monkeypatch.setattr(scoring, "model", FakeModel(anomaly_map))
    monkeypatch.setattr(scoring, "settings", SETTINGS)
    return scoring.run(Request("POST", body))


def test_hot_blob_gives_one_defect_box(monkeypatch):
    anomaly_map = np.zeros((1, 1, 64, 64), np.float32)
    anomaly_map[0, 0, 20:30, 40:50] = 5.0
    response = score(monkeypatch, anomaly_map, request_body(np.zeros((480, 800, 3), np.uint8)))
    assert response.status == 200
    assert json.loads(response.body)[0]["anomaly_score"] >= 0.5
    (box,) = parse_response(response.body.encode(), 0.5, 0.0)
    assert box.label == "defect" and box.score >= 0.5
    assert box.left <= 40 / 64 and box.right >= 50 / 64 and box.top <= 20 / 64 and box.bottom >= 30 / 64


def test_flat_map_gives_no_box(monkeypatch):
    response = score(monkeypatch, np.full((1, 1, 64, 64), 0.2, np.float32),
                     request_body(np.zeros((480, 800, 3), np.uint8)))
    result = json.loads(response.body)[0]
    assert result["boxes"] == [] and result["anomaly_score"] < 0.5


def test_invalid_requests_give_400(monkeypatch):
    flat = np.zeros((1, 1, 64, 64), np.float32)
    for body in (b"not json", json.dumps({"input_data": {"data": ["!!!"]}}).encode(),
                 json.dumps({"input_data": {"data": [base64.b64encode(b"no jpeg").decode()]}}).encode()):
        response = score(monkeypatch, flat, body)
        assert response.status == 400 and "error" in json.loads(response.body)


def test_get_is_healthy():
    response = scoring.run(Request("GET"))
    assert response.status == 200 and json.loads(response.body) == {"status": "ok"}


def test_converter_and_scoring_preprocessing_are_identical():
    image = np.random.default_rng(0).integers(0, 256, (480, 800, 3), dtype=np.uint8)
    expected = convert_qnn.preprocess(image, 64, 64, "stretch", "unit")
    assert np.array_equal(scoring.preprocess(image, SETTINGS), expected)


def test_find_settings_in_the_single_subfolder(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "settings.json").write_text("{}")
    assert scoring.find_settings(str(tmp_path)) == str(tmp_path / "model" / "settings.json")
