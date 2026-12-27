"""Runbook 1: trains an anomalib model on good pictures only and exports its raw anomaly map as a static-shape ONNX.

Output folder (registered as a model): model.onnx, settings.json, metrics.json and a few overlay PNGs.
Exit codes: 0 success, 2 invalid input, 3 export check failed, 1 other errors.

Local CPU run:
  python train.py --data ../../data/Training_pics --model Stfpm --model-args "backbone=resnet18" \
    --image-size 64,64 --max-steps 5 --output out
"""

import argparse
import ast
import json
import os
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from synth_defects import KINDS, synth_defect

EXTENSIONS = (".jpg", ".jpeg", ".png")
BLUR_SIGMA = 2.0       # post-processing of SPEC.md 8.3, written to settings.json
MIN_AREA = 0.0004
MAX_REGIONS = 10


def parse_model_args(text: str) -> dict:
    """'key=value;key=value' -> dict, values as Python literals when possible, else strings. '-' = no arguments."""
    result = {}
    if text.strip() in ("", "-"):
        return result
    for item in text.split(";"):
        key, _, value = item.partition("=")
        try:
            result[key.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            result[key.strip()] = value.strip()
    return result


def compute_threshold(low: float, max_val_score: float, margin: float) -> float:
    return low + (max_val_score - low) * (1 + margin)


def normalise(anomaly_map: np.ndarray, low: float, threshold: float) -> np.ndarray:
    """0.5 is the decision value for every model."""
    return np.clip(0.5 * (anomaly_map - low) / (threshold - low), 0, 1)


def preprocess(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """BGR picture -> [1, 3, H, W] RGB 0..1, the same as the converter and the scoring script."""
    rgb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_AREA)
    return (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]


def auroc(negatives, positives) -> float:
    """Probability that a positive scores higher than a negative (ties count half)."""
    neg, pos = np.asarray(negatives)[:, None], np.asarray(positives)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def overlay(image: np.ndarray, norm_map: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.6, cv2.resize(heat, (image.shape[1], image.shape[0])), 0.4, 0)


def export_onnx(lightning_model, height: int, width: int, path: Path):
    """Exports only the raw anomaly map: [1, 3, H, W] RGB 0..1 -> [1, 1, H, W], without pre- and post-processor."""
    import torch

    transform = getattr(lightning_model.pre_processor, "transform", None)
    normalize = [t for t in getattr(transform, "transforms", [transform]) if type(t).__name__ == "Normalize"]

    class AnomalyMapOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = lightning_model.model.eval()
            mean, std = (normalize[0].mean, normalize[0].std) if normalize else ([0.0] * 3, [1.0] * 3)
            self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1))

        def forward(self, x):
            anomaly_map = self.model((x - self.mean) / self.std).anomaly_map
            return anomaly_map.reshape(1, 1, *anomaly_map.shape[-2:])

    wrapper = AnomalyMapOnly().cpu().eval()
    with torch.no_grad():
        torch.onnx.export(wrapper, (torch.rand(1, 3, height, width),), str(path), dynamo=True, opset_version=18,
                          input_names=["input"], output_names=["anomaly_map"], external_data=False)
    return wrapper


def check_export(wrapper, path: Path, samples: list) -> str | None:
    """Returns an error message, or None if the ONNX model is static and gives the torch output."""
    import onnx
    import onnxruntime
    import torch

    graph = onnx.load(str(path)).graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        return f"expected one input and one output, got {len(graph.input)} and {len(graph.output)}"
    for value in (graph.input[0], graph.output[0]):
        if any(d.dim_value <= 0 for d in value.type.tensor_type.shape.dim):
            return f"{value.name} has a dynamic dimension"
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for sample in samples:
        with torch.no_grad():
            expected = wrapper(torch.from_numpy(sample)).numpy()
        actual = session.run(None, {"input": sample})[0]
        if actual.shape != expected.shape or np.abs(actual - expected).max() > 1e-3 * np.abs(expected).max():
            return "the ONNX Runtime output differs from the torch output"
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="folder with good pictures")
    parser.add_argument("--model", default="EfficientAd", help="anomalib model class")
    parser.add_argument("--model-args", default="model_size=small", help="key=value;key=value, '-' = none")
    parser.add_argument("--image-size", default="256,256", help="H,W")
    parser.add_argument("--max-steps", type=int, default=70000)
    parser.add_argument("--max-minutes", type=float, default=150)
    parser.add_argument("--threshold-margin", type=float, default=0.25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    paths = sorted(p for p in Path(args.data).rglob("*") if p.suffix.lower() in EXTENSIONS)
    if len(paths) < 10:
        print(f"At least 10 pictures are needed in {args.data}, found {len(paths)}")
        return 2
    import anomalib.models
    model_class = getattr(anomalib.models, args.model, None)
    if not isinstance(model_class, type):
        print(f"Unknown model {args.model}. Available: {', '.join(n for n in anomalib.models.__all__ if n[0].isupper())}")
        return 2
    height, width = (int(v) for v in args.image_size.split(","))
    model_args = parse_model_args(args.model_args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Seeded 70/15/15 split
    random.Random(0).shuffle(paths)
    n_eval = round(len(paths) * 0.15)
    val, test, train = paths[:n_eval], paths[n_eval:2 * n_eval], paths[2 * n_eval:]
    print(f"{len(train)} training, {len(val)} validation, {len(test)} test pictures")

    from anomalib.data import Folder
    from anomalib.engine import Engine

    with tempfile.TemporaryDirectory() as work:
        for name, group in (("train", train), ("val", val)):
            (Path(work) / name).mkdir()
            for p in group:
                (Path(work) / name / p.name).symlink_to(p.resolve())
        batch = 1 if args.model == "EfficientAd" else min(32, len(train))
        datamodule = Folder(name="good", root=work, normal_dir="train", normal_test_dir="val",
                            test_split_mode="from_dir", val_split_mode="same_as_test",
                            train_batch_size=batch, eval_batch_size=batch, num_workers=2, seed=0)
        model = model_class(**model_args, pre_processor=model_class.configure_pre_processor(image_size=(height, width)),
                            post_processor=False, evaluator=False, visualizer=False)
        engine = Engine(max_steps=args.max_steps, max_time={"minutes": args.max_minutes}, logger=False,
                        default_root_dir=Path(work) / "results")
        started = time.time()
        engine.fit(model=model, datamodule=datamodule)
        engine.validate(model=model, datamodule=datamodule)  # EfficientAd computes its map quantiles here
        train_seconds = time.time() - started

    images = {p: cv2.imread(str(p)) for p in val + test}
    model_path = output / "model.onnx"
    wrapper = export_onnx(model, height, width, model_path)
    error = check_export(wrapper, model_path, [preprocess(images[p], height, width) for p in test[:3]])
    if error:
        print(f"Export check failed: {error}")
        return 3

    # Threshold and metrics on the exported model, with the post-processing of the scoring script
    import onnxruntime
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def raw_map(image):
        anomaly_map = session.run(None, {"input": preprocess(image, height, width)})[0][0, 0]
        return cv2.GaussianBlur(anomaly_map, (0, 0), BLUR_SIGMA)

    val_maps = [raw_map(images[p]) for p in val]
    low = float(np.median(val_maps))
    threshold = compute_threshold(low, max(float(m.max()) for m in val_maps), args.threshold_margin)
    good_scores = [float(normalise(raw_map(images[p]), low, threshold).max()) for p in test]
    rng = np.random.default_rng(0)
    defect_scores, overlays = [], []
    for p in test:
        for kind in KINDS:
            defect = synth_defect(images[p], kind, rng)
            norm_map = normalise(raw_map(defect), low, threshold)
            defect_scores.append(float(norm_map.max()))
            if len(overlays) < 8:
                overlays.append(overlay(defect, norm_map))
    metrics = {
        "good_test_max": max(good_scores),
        "synthetic_auroc": auroc(good_scores, defect_scores),
        "synthetic_recall": float(np.mean(np.array(defect_scores) >= 0.5)),
        "train_seconds": train_seconds,
    }

    settings = {
        "task": "anomaly",
        "model_file": "model.onnx",
        "input": {"shape": [1, 3, height, width], "color": "RGB", "resize": "stretch", "scale": "unit"},
        "output": "anomaly_map",
        "anomaly": {"low": low, "threshold": threshold, "blur_sigma": BLUR_SIGMA, "min_area": MIN_AREA,
                    "max_regions": MAX_REGIONS},
        "training": {"model": args.model, "model_args": model_args, "max_steps": args.max_steps},
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for i, picture in enumerate(overlays):
        cv2.imwrite(str(output / f"overlay_{i}.png"), picture)
    print(json.dumps(metrics, indent=2))

    if os.environ.get("MLFLOW_TRACKING_URI"):  # set by Azure ML
        import mlflow
        mlflow.log_params({"model": args.model, "model_args": args.model_args, "image_size": args.image_size,
                           "max_steps": args.max_steps, "max_minutes": args.max_minutes,
                           "threshold_margin": args.threshold_margin})
        mlflow.log_metrics(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
