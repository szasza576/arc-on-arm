import json

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import convert_qnn


def save(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def weight(name, shape, rng):
    return numpy_helper.from_array(rng.normal(0, 0.1, shape).astype(np.float32), name)


@pytest.fixture
def pictures(tmp_path):
    folder = tmp_path / "pictures"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        cv2.imwrite(str(folder / f"{i}.jpg"), rng.integers(0, 256, (48, 80, 3), dtype=np.uint8))
    return folder


@pytest.fixture
def anomaly_model(tmp_path):
    """One conv, dynamic batch: [N, 3, 32, 32] -> anomaly_map [N, 1, 32, 32], with settings.json."""
    folder = tmp_path / "model"
    folder.mkdir()
    rng = np.random.default_rng(0)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w"], ["anomaly_map"], pads=[1, 1, 1, 1])], "anomaly",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 32, 32])],
        [helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, ["N", 1, 32, 32])],
        [weight("w", (1, 3, 3, 3), rng)])
    save(graph, folder / "model.onnx")
    settings = {"task": "anomaly", "model_file": "model.onnx", "output": "anomaly_map",
                "input": {"shape": [1, 3, 32, 32], "color": "RGB", "resize": "stretch", "scale": "unit"},
                "anomaly": {"low": 0.0, "threshold": 0.3, "blur_sigma": 2.0, "min_area": 0.0004, "max_regions": 10}}
    (folder / "settings.json").write_text(json.dumps(settings))
    return folder


@pytest.fixture
def yolo_model(tmp_path):
    """Three raw heads [1, 3, g, g, 6] and a decoded output [1, boxes, 6], like the AutoML YOLOv5 export."""
    rng = np.random.default_rng(0)
    nodes, init, heads = [], [weight(f"w{s}", (18, 3, s, s), rng) for s in (8, 16, 32)], []
    init.append(numpy_helper.from_array(np.array([1, -1, 6], np.int64), "flat"))
    for s in (8, 16, 32):
        g = 64 // s
        init.append(numpy_helper.from_array(np.array([1, 3, 6, g, g], np.int64), f"shape{s}"))
        nodes += [helper.make_node("Conv", ["images", f"w{s}"], [f"c{s}"], strides=[s, s]),
                  helper.make_node("Reshape", [f"c{s}", f"shape{s}"], [f"r{s}"]),
                  helper.make_node("Transpose", [f"r{s}"], [f"head{s}"], perm=[0, 1, 3, 4, 2]),
                  helper.make_node("Reshape", [f"head{s}", "flat"], [f"f{s}"])]
        heads.append(helper.make_tensor_value_info(f"head{s}", TensorProto.FLOAT, [1, 3, g, g, 6]))
    nodes.append(helper.make_node("Concat", ["f8", "f16", "f32"], ["output"], axis=1))
    graph = helper.make_graph(
        nodes, "yolo", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 252, 6]), *heads], init)
    save(graph, tmp_path / "yolo.onnx")
    return tmp_path / "yolo.onnx"


def test_anomaly_preset(anomaly_model, pictures, tmp_path):
    out = tmp_path / "out"
    assert convert_qnn.main(["--model", str(anomaly_model), "--images", str(pictures), "--preset", "anomaly",
                             "--output", str(out)]) == 0
    model = onnx.load(str(out / "model.qdq.onnx"))
    assert {"QuantizeLinear", "DequantizeLinear"} <= {n.op_type for n in model.graph.node}
    assert [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim] == [1, 3, 32, 32]
    settings = json.loads((out / "settings.json").read_text())
    original = json.loads((anomaly_model / "settings.json").read_text())
    assert {k: v for k, v in settings.items() if k != "qnn"} == original
    assert settings["qnn"]["model_file"] == "model.qdq.onnx"
    assert {"pearson_min", "decision_agreement"} <= set(settings["qnn"])


def test_yolov5_preset_keeps_the_three_heads(yolo_model, pictures, tmp_path):
    out = tmp_path / "out"
    assert convert_qnn.main(["--model", str(yolo_model), "--images", str(pictures), "--preset", "yolov5",
                             "--input-size", "64", "--samples", "8", "--output", str(out)]) == 0
    outputs = [o.name for o in onnx.load(str(out / "model.qdq.onnx")).graph.output]
    assert sorted(outputs) == ["head16", "head32", "head8"]
    assert "decision_agreement" not in json.loads((out / "settings.json").read_text())["qnn"]


def test_unknown_output_exits_2(anomaly_model, pictures, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        convert_qnn.main(["--model", str(anomaly_model), "--images", str(pictures), "--outputs", "nope",
                          "--output", str(tmp_path / "out")])
    assert exit_info.value.code == 2 and "anomaly_map" in capsys.readouterr().out


def test_no_pictures_exits_2(anomaly_model, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as exit_info:
        convert_qnn.main(["--model", str(anomaly_model), "--images", str(tmp_path / "empty"),
                          "--output", str(tmp_path / "out")])
    assert exit_info.value.code == 2


def test_calibration_samples():
    images = [np.zeros((48, 80, 3), np.uint8)] * 2
    assert len(convert_qnn.calibration_pictures(images, 10, 0.0)) == 10
    assert len(convert_qnn.calibration_pictures(images, 0, 0.5)) == 3


def test_letterbox_keeps_the_aspect_ratio():
    x = convert_qnn.preprocess(np.full((40, 80, 3), 255, np.uint8), 64, 64, "letterbox", "byte")
    assert x.shape == (1, 3, 64, 64)
    assert x[0, 0, 0, 0] == 114 and x[0, 0, 32, 32] == 255
