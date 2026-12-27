"""Runbook 2: converts a computer vision ONNX model to a quantized QDQ model for the Qualcomm NPU (Hexagon HTP v68).

The NPU runs only static-shape graphs with 8 or 16 bit integers. The calibration pictures set the value ranges,
so use pictures of the real environment. Presets (explicit options override them):
  yolov5   AutoML YOLOv5: 640 letterbox, 0-255, keeps only the three raw heads (the box decoding mixes pixel
           coordinates with probabilities, which doesn't survive the quantization; the scoring script does it)
  anomaly  heatmap model of use-cases/anomaly: input from settings.json, all pictures, 30 % perturbed samples
  none     input from settings.json or the model, all outputs

python convert_qnn.py --model DIR|model.onnx --images DIR --preset anomaly --output out
Exit codes: 0 success, 2 invalid input.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = (".jpg", ".jpeg", ".png")
YOLOV5_HEADS = "yolov5-heads"
PRESETS = {
    "yolov5": {"input_size": "640", "resize": "letterbox", "scale": "byte", "outputs": YOLOV5_HEADS, "samples": 32,
               "perturb": 0.0},
    # Calibrating on good pictures only would clip the range just above the good values, so a real defect could
    # never reach the threshold. Solid rectangles on some samples add anomalous values to the calibration set.
    "anomaly": {"samples": 0, "perturb": 0.3},
    "none": {"samples": 0, "perturb": 0.0},
}


def fail(message: str):
    print(message)
    raise SystemExit(2)


def preprocess(image: np.ndarray, height: int, width: int, resize: str = "stretch", scale: str = "unit",
               mean=None, std=None) -> np.ndarray:
    """BGR picture -> [1, 3, H, W] float32 RGB. The scoring scripts do the same."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if resize == "letterbox":  # keep the aspect ratio, gray padding (YOLOv5)
        s = min(width / rgb.shape[1], height / rgb.shape[0])
        new_w, new_h = round(rgb.shape[1] * s), round(rgb.shape[0] * s)
        top, left = (height - new_h) // 2, (width - new_w) // 2
        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = cv2.resize(rgb, (new_w, new_h))
        rgb = canvas
    else:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32) / (255 if scale == "unit" else 1)
    if mean is not None:
        x = (x - np.float32(mean)) / np.float32(std)
    return x.transpose(2, 0, 1)[None]


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random crop, flip, brightness and contrast for extra samples when there are few pictures."""
    h, w = image.shape[:2]
    s = rng.uniform(0.5, 1.0)
    ch, cw = int(h * s), int(w * s)
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    out = image[y:y + ch, x:x + cw].astype(np.float32)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out *= rng.uniform(0.7, 1.3)
    out = (out - out.mean()) * rng.uniform(0.8, 1.2) + out.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def perturb(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """1-3 random solid rectangles, side 3-12 % of the picture."""
    out = image.copy()
    h, w = out.shape[:2]
    for _ in range(int(rng.integers(1, 4))):
        rh, rw = int(rng.uniform(0.03, 0.12) * h) + 1, int(rng.uniform(0.03, 0.12) * w) + 1
        y, x = int(rng.integers(0, h - rh)), int(rng.integers(0, w - rw))
        out[y:y + rh, x:x + rw] = rng.integers(0, 256, 3)
    return out


def calibration_pictures(images: list, samples: int, perturb_fraction: float) -> list:
    rng = np.random.default_rng(0)
    result = list(images)
    while len(result) < samples:
        result.append(augment(images[len(result) % len(images)], rng))
    return result + [perturb(result[i % len(result)], rng) for i in range(round(perturb_fraction * len(result)))]


def anomalous(output: np.ndarray, anomaly: dict) -> bool:
    """Decision of the post-processing (SPEC.md 8.3): max of the blurred, normalised map >= 0.5."""
    m = cv2.GaussianBlur(output.reshape(output.shape[-2:]).astype(np.float32), (0, 0), anomaly["blur_sigma"])
    return 0.5 * (m.max() - anomaly["low"]) / (anomaly["threshold"] - anomaly["low"]) >= 0.5


def find_model(path: Path) -> Path:
    """model.onnx in the folder or in its single subfolder (Azure ML model inputs), or the given file."""
    if path.is_file():
        return path
    if not (path / "model.onnx").exists():
        subfolders = [p for p in path.iterdir() if p.is_dir()]
        if len(subfolders) == 1:
            return find_model(subfolders[0])
        fail(f"No model.onnx in {path}")
    return path / "model.onnx"


def prepare(model_path: Path, height: int, width: int, outputs: str | None, work: Path) -> Path:
    """Static input shape, folded shape calculations, only the kept outputs, opset >= 13."""
    import onnx
    import onnx.utils
    import onnx.version_converter
    import onnxruntime
    from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed

    model = onnx.load(str(model_path))
    make_input_shape_fixed(model.graph, model.graph.input[0].name, [1, 3, height, width])
    for output in model.graph.output:
        for dim in output.type.tensor_type.shape.dim:
            dim.ClearField("dim_param")
    onnx.save(model, str(work / "static.onnx"))

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(work / "folded.onnx")
    onnxruntime.InferenceSession(str(work / "static.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    model = onnx.shape_inference.infer_shapes(onnx.load(str(work / "folded.onnx")), strict_mode=True)

    names = [o.name for o in model.graph.output]
    if outputs == YOLOV5_HEADS:
        keep = [o.name for o in model.graph.output if len(o.type.tensor_type.shape.dim) == 5]
        if len(keep) != 3:
            fail(f"The three raw YOLOv5 heads were not found in the outputs: {', '.join(names)}")
    elif outputs:
        keep = outputs.split(",")
        if set(keep) - set(names):
            fail(f"Unknown output(s) {', '.join(sorted(set(keep) - set(names)))}. Available: {', '.join(names)}")
    else:
        keep = names
    if keep != names:
        model = onnx.utils.Extractor(model).extract_model([model.graph.input[0].name], keep)
    if next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")) < 13:
        model = onnx.version_converter.convert_version(model, 13)  # MaxPool can be quantized only from opset 12
    onnx.save(model, str(work / "prepared.onnx"))
    return work / "prepared.onnx"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="ONNX file, or folder with model.onnx (+ settings.json)")
    parser.add_argument("--images", required=True, help="calibration pictures (searched recursively)")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="none")
    parser.add_argument("--input-size", help="N or H,W")
    parser.add_argument("--resize", choices=["stretch", "letterbox"])
    parser.add_argument("--scale", choices=["unit", "byte"], help="unit = 0..1, byte = 0..255")
    parser.add_argument("--mean", help="per channel, e.g. 0.485,0.456,0.406 (after the scale)")
    parser.add_argument("--std", help="per channel, e.g. 0.229,0.224,0.225")
    parser.add_argument("--outputs", help="graph outputs to keep, a,b (default: all)")
    parser.add_argument("--activation", choices=["uint8", "uint16"], default="uint16",
                        help="uint16 is more accurate, uint8 is faster")
    parser.add_argument("--samples", type=int, help="minimum calibration samples, fewer pictures are augmented")
    parser.add_argument("--perturb", type=float, help="fraction of extra samples with random solid rectangles")
    args = parser.parse_args(argv)

    model_path = find_model(Path(args.model))
    settings_path = model_path.parent / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    model_input = settings.get("input", {})
    option = {k: v for k, v in vars(args).items() if v is not None}
    option = {**PRESETS[args.preset], **option}

    import onnx
    if "input_size" in option:
        size = [int(v) for v in option["input_size"].split(",")]
    else:
        size = model_input.get("shape", [d.dim_value for d in onnx.load(str(model_path), load_external_data=False)
                                         .graph.input[0].type.tensor_type.shape.dim])[2:]
    height, width = (size * 2)[:2] if len(size) == 1 else size
    if height <= 0 or width <= 0:
        fail("The model has a dynamic input size, set --input-size")
    resize = option.get("resize", model_input.get("resize", "stretch"))
    scale = option.get("scale", model_input.get("scale", "unit"))
    mean = [float(v) for v in option["mean"].split(",")] if "mean" in option else None
    std = [float(v) for v in option["std"].split(",")] if "std" in option else None

    paths = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not paths:
        fail(f"No calibration pictures in {args.images}")
    pictures = calibration_pictures([cv2.imread(str(p)) for p in paths], option["samples"], option["perturb"])
    arrays = [preprocess(p, height, width, resize, scale, mean, std) for p in pictures]
    print(f"{len(paths)} picture(s), {len(arrays)} calibration sample(s), input {height}x{width}, {resize}, {scale}")

    import onnxruntime
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

    class Reader(CalibrationDataReader):
        def __init__(self, name):
            self.samples = iter([{name: a} for a in arrays])

        def get_next(self):
            return next(self.samples, None)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    qdq_path = output / "model.qdq.onnx"
    with tempfile.TemporaryDirectory() as work:
        prepared = prepare(model_path, height, width, option.get("outputs"), Path(work))
        quant_input = Path(work) / "qnn.onnx"
        if not qnn_preprocess_model(str(prepared), str(quant_input)):
            quant_input = prepared
        input_name = onnx.load(str(prepared)).graph.input[0].name
        activation = QuantType.QUInt16 if args.activation == "uint16" else QuantType.QUInt8
        config = get_qnn_qdq_config(str(quant_input), Reader(input_name), activation_type=activation,
                                    weight_type=QuantType.QUInt8)
        quantize(str(quant_input), str(qdq_path), config)

        # Float vs quantized on the CPU, with the calibration samples
        cpu = ["CPUExecutionProvider"]
        float_session = onnxruntime.InferenceSession(str(prepared), providers=cpu)
        quant_session = onnxruntime.InferenceSession(str(qdq_path), providers=cpu)
        pearson, agreement = [], []
        for x in arrays:
            expected, actual = float_session.run(None, {input_name: x}), quant_session.run(None, {input_name: x})
            pearson += [float(np.corrcoef(e.ravel(), a.ravel())[0, 1]) for e, a in zip(expected, actual)]
            if settings.get("task") == "anomaly":
                agreement.append(anomalous(expected[0], settings["anomaly"]) == anomalous(actual[0], settings["anomaly"]))

    metrics = {"pearson_min": float(np.nan_to_num(min(pearson)))}
    if agreement:
        metrics["decision_agreement"] = float(np.mean(agreement))
    for extra in list(model_path.parent.glob("*.json")) + list(model_path.parent.glob("*.txt")):
        shutil.copy(extra, output / extra.name)
    settings["qnn"] = {"model_file": qdq_path.name, "activation": args.activation, **metrics}
    (output / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"Quantized model saved: {qdq_path}\n{json.dumps(metrics)}")

    if os.environ.get("MLFLOW_TRACKING_URI"):  # set by Azure ML
        import mlflow
        mlflow.log_params({"preset": args.preset, "activation": args.activation, "samples": len(arrays)})
        mlflow.log_metrics(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
