import json

import numpy as np
import onnx
import pytest

import train
from synth_defects import KINDS, synth_defect


def test_threshold_and_normalisation():
    threshold = train.compute_threshold(0.05, 0.30, 0.25)
    assert threshold == pytest.approx(0.3625)
    assert train.normalise(np.float32(0.3625), 0.05, threshold) == pytest.approx(0.5)
    assert train.normalise(np.float32(0.0), 0.05, threshold) == 0


def test_model_args():
    assert train.parse_model_args("model_size=small;lr=0.001;pad_maps=False") == \
        {"model_size": "small", "lr": 0.001, "pad_maps": False}
    assert train.parse_model_args("-") == {}


def test_synthetic_defects_change_the_picture():
    image = np.random.default_rng(1).integers(0, 256, (480, 800, 3), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for kind in KINDS:
        assert (synth_defect(image, kind, rng) != image).any()


def test_unknown_model_exits_2(tmp_path):
    pytest.importorskip("anomalib")
    data = train.Path(__file__).resolve().parents[2] / "data" / "Training_pics"
    assert train.main(["--data", str(data), "--model", "Nope", "--output", str(tmp_path)]) == 2


def test_too_few_pictures_exits_2(tmp_path):
    assert train.main(["--data", str(tmp_path), "--output", str(tmp_path / "out")]) == 2


def test_stfpm_cpu_run(tmp_path):
    """SPEC.md AC 16, about 1-2 minutes on a CPU."""
    pytest.importorskip("anomalib")
    data = train.Path(__file__).resolve().parents[2] / "data" / "Training_pics"
    assert train.main(["--data", str(data), "--model", "Stfpm", "--model-args", "backbone=resnet18",
                       "--image-size", "64,64", "--max-steps", "5", "--output", str(tmp_path)]) == 0
    graph = onnx.load(str(tmp_path / "model.onnx")).graph
    shapes = [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in (*graph.input, *graph.output)]
    assert shapes == [[1, 3, 64, 64], [1, 1, 64, 64]]
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["input"]["shape"] == [1, 3, 64, 64] and settings["output"] == "anomaly_map"
    assert settings["anomaly"]["threshold"] > settings["anomaly"]["low"]
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics) == {"good_test_max", "synthetic_auroc", "synthetic_recall", "train_seconds"}
