# Converts the YOLOv5 ONNX model of AzureML AutoML to a quantized model for the Qualcomm NPU (Hexagon HTP v68).
# The NPU runs only static-shape graphs with 8 or 16 bit integers. The box decoding is cut from the model because it
# mixes pixel coordinates with probabilities, which doesn't survive the quantization. The scoring script does it.
#
# pip install onnx==1.23.2 onnxruntime==1.24.2 sympy pillow numpy
# python convert-qnn.py --model ./model/model.onnx --images ./calibration-pictures

import argparse
import glob
import os
import random
import tempfile

import numpy as np
import onnx
import onnx.utils
import onnx.version_converter
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model
from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed
from PIL import Image, ImageEnhance

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True, help='Path of the original ONNX model')
parser.add_argument('--images', type=str, required=True, help='Folder with calibration pictures (jpg or png), ideally 50-100 from the real environment')
parser.add_argument('--img_size', type=int, default=640, help='Input size of the model')
parser.add_argument('--activation', choices=['uint8', 'uint16'], default='uint16', help='uint16 is more accurate, uint8 is faster')
parser.add_argument('--samples', type=int, default=32, help='Minimum number of calibration samples, fewer pictures are augmented')
args = parser.parse_args()

def prepare_image(img):
    # Same as in the scoring script: keep the aspect ratio, gray padding, RGB values between 0 and 255
    scale = min(args.img_size / img.width, args.img_size / img.height)
    width, height = round(img.width * scale), round(img.height * scale)
    canvas = Image.new("RGB", (args.img_size, args.img_size), (114, 114, 114))
    canvas.paste(img.resize((width, height), Image.BILINEAR), ((args.img_size - width) // 2, (args.img_size - height) // 2))
    return np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None]

def augment(img, rnd):
    scale = rnd.uniform(0.5, 1.0)
    width, height = int(img.width * scale), int(img.height * scale)
    x, y = rnd.randint(0, img.width - width), rnd.randint(0, img.height - height)
    img = img.crop((x, y, x + width, y + height))
    if rnd.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = ImageEnhance.Brightness(img).enhance(rnd.uniform(0.7, 1.3))
    return ImageEnhance.Contrast(img).enhance(rnd.uniform(0.8, 1.2))

class ImageReader(CalibrationDataReader):
    def __init__(self, input_name, paths):
        rnd = random.Random(0)
        images = [Image.open(p).convert("RGB") for p in paths]
        samples = list(images)
        while len(samples) < args.samples:
            samples.append(augment(images[len(samples) % len(images)], rnd))
        self.samples = iter([{input_name: prepare_image(s)} for s in samples])

    def get_next(self):
        return next(self.samples, None)

image_paths = sorted(p for ext in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(args.images, f"*.{ext}")))
if not image_paths:
    raise SystemExit(f"No calibration pictures in {args.images}")
output_path = args.model.rsplit('.', 1)[0] + '.qdq.onnx'

with tempfile.TemporaryDirectory() as temp_dir:
    static_path, folded_path = os.path.join(temp_dir, 'static.onnx'), os.path.join(temp_dir, 'folded.onnx')
    heads_path, prepared_path = os.path.join(temp_dir, 'heads.onnx'), os.path.join(temp_dir, 'prepared.onnx')

    print("--> Set static input shape")
    onnx_model = onnx.load(args.model)
    make_input_shape_fixed(onnx_model.graph, onnx_model.graph.input[0].name, [1, 3, args.img_size, args.img_size])
    for output in onnx_model.graph.output:
        for dim in output.type.tensor_type.shape.dim:
            dim.ClearField("dim_param")
    onnx.save(onnx_model, static_path)

    print("--> Fold the shape calculations")
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = folded_path
    onnxruntime.InferenceSession(static_path, sess_options=options, providers=["CPUExecutionProvider"])
    onnx_model = onnx.shape_inference.infer_shapes(onnx.load(folded_path), strict_mode=True)

    print("--> Cut the box decoding")
    heads = [o.name for o in onnx_model.graph.output if len(o.type.tensor_type.shape.dim) == 5]
    if len(heads) != 3:
        raise SystemExit("The raw YOLOv5 outputs were not found in the model")
    onnx_model = onnx.utils.Extractor(onnx_model).extract_model([onnx_model.graph.input[0].name], heads)
    onnx_model = onnx.version_converter.convert_version(onnx_model, 13)  # MaxPool can be quantized only from opset 12
    onnx.save(onnx_model, heads_path)

    print(f"--> Quantize with {len(image_paths)} picture(s)")
    if not qnn_preprocess_model(heads_path, prepared_path):
        prepared_path = heads_path
    config = get_qnn_qdq_config(
        prepared_path,
        ImageReader(onnx_model.graph.input[0].name, image_paths),
        activation_type=QuantType.QUInt16 if args.activation == 'uint16' else QuantType.QUInt8,
        weight_type=QuantType.QUInt8,
    )
    quantize(prepared_path, output_path, config)

print(f"Quantized model saved: {output_path}")
