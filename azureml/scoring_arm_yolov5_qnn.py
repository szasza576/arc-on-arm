import os
import base64
import json
import time
import cv2
import numpy as np

from azureml.contrib.services.aml_request import rawhttp
from azureml.contrib.services.aml_response import AMLResponse
import onnxruntime
import onnxruntime_qnn

# The box decoding is cut from the NPU model (see model-convert/convert_qnn.py, preset yolov5), hence it runs here.
# Standard YOLOv5 anchors (w, h) for the strides 8, 16 and 32.
ANCHORS = np.array([
    [[10, 13], [16, 30], [33, 23]],
    [[30, 61], [62, 45], [59, 119]],
    [[116, 90], [156, 198], [373, 326]]
], dtype=np.float32)

def image_preprocess(request_data):
    request_json = json.loads(request_data)
    image_base64 = request_json["input_data"]["data"][0]

    # Decode the base64 string to bytes
    image = base64.b64decode(image_base64)

    np_img = np.frombuffer(image, np.uint8)
    ori_img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    if ori_img is None:
        raise ValueError("Invalid image format")

    # Resize with the original aspect ratio and fill the rest with gray
    img_height, img_width = ori_img.shape[:2]
    scale = min(img_size / img_width, img_size / img_height)
    new_width, new_height = round(img_width * scale), round(img_height * scale)
    left, top = (img_size - new_width) // 2, (img_size - new_height) // 2
    img = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
    img[top:top + new_height, left:left + new_width] = cv2.resize(ori_img, (new_width, new_height))

    # The model expects RGB values between 0 and 255
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.transpose(img, (2, 0, 1))  # Channel first --> CHW
    img = np.expand_dims(img, axis=0).astype(np.float32)

    return img, (left, top, new_width, new_height)

def decode_heads(heads):
    # Each head is [1, 3, grid, grid, 5 + classes], the result is [boxes, 5 + classes] in input pixels
    predictions = []
    for head, anchors in zip(sorted(heads, key=lambda h: -h.shape[2]), ANCHORS):
        grid_size = head.shape[2]
        stride = img_size / grid_size
        values = 1 / (1 + np.exp(-head[0]))
        grid_y, grid_x = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
        grid = np.stack([grid_x, grid_y], axis=-1)[None]
        xy = (values[..., 0:2] * 2 - 0.5 + grid) * stride
        wh = (values[..., 2:4] * 2) ** 2 * anchors[:, None, None, :]
        predictions.append(np.concatenate([xy, wh, values[..., 4:]], axis=-1).reshape(-1, head.shape[-1]))
    return np.concatenate(predictions)

def postprocess(outputs, area, labels, confidence_thres=0.3, iou_thres=0.1):
    # Filter out low confidence findings based on box confidence
    outputs = outputs[outputs[:, 4] >= confidence_thres]
    left, top, width, height = area

    # Lists to store the bounding boxes, scores, and class IDs of the detections
    boxes = []
    scores = []
    class_ids = []

    for output in outputs:
        # Find the class with the maximum score
        class_id = int(np.argmax(output[5:]))
        if output[5 + class_id] < confidence_thres:
            continue

        # Box as top left corner, width and height, relative to the original picture
        x, y, w, h = output[:4]
        boxes.append([float((x - w / 2 - left) / width), float((y - h / 2 - top) / height), float(w / width), float(h / height)])
        scores.append(float(output[4]))
        class_ids.append(class_id)

    # Apply non-maximum suppression to filter out overlapping bounding boxes
    indices = cv2.dnn.NMSBoxes(boxes, scores, confidence_thres, iou_thres)

    detections = []
    for i in indices:
        x, y, w, h = boxes[i]
        detections.append({
            "box": {
                "topX": max(x, 0.0),
                "topY": max(y, 0.0),
                "bottomX": min(x + w, 1.0),
                "bottomY": min(y + h, 1.0)
            },
            "label": labels[class_ids[i]],
            "score": scores[i]
        })
    return json.dumps([{'boxes': detections}])

def inference(request_data):
    full_process = time.time()
    img, area = image_preprocess(request_data)
    inference_start = time.time()
    heads = model.run(None, {model.get_inputs()[0].name: img})
    print(f"inference time: {(time.time() - inference_start) * 1000:.1f} ms")
    inference_result = postprocess(decode_heads(heads), area, classes, confidence_thres=box_score_thresh, iou_thres=nms_iou_thresh)
    print(f"processing time: {(time.time() - full_process) * 1000:.1f} ms")
    return inference_result

def load_model(model_path):
    # Find the NPU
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
        "htp_graph_finalization_optimization_mode": "3"
    })
    return onnxruntime.InferenceSession(model_path, sess_options=options)

def init():
    global model
    global img_size
    global nms_iou_thresh
    global box_score_thresh
    global classes

    print("Running the initializations")
    model_dir = os.path.join(os.getenv('AZUREML_MODEL_DIR'), 'model')

    with open(os.path.join(model_dir, 'settings.json')) as file:
        model_settings = json.load(file)
    with open(os.path.join(model_dir, 'labels.json')) as file:
        classes = json.load(file)

    # Extract model configuration parameters
    img_size = model_settings['img_size']
    nms_iou_thresh = model_settings['nms_iou_thresh']
    box_score_thresh = model_settings['box_score_thresh']

    # Load the model. The NPU needs the quantized version.
    model = load_model(os.path.join(model_dir, 'model.qdq.onnx'))
    print("Model loaded to the NPU")

@rawhttp
def run(request):
    if request.method == "GET":
        response_body = str.encode(request.full_path)
        return AMLResponse(response_body, 200)

    elif request.method == "POST":
        request_body = request.get_data()
        result = str.encode(inference(request_body))
        return AMLResponse(result, 200)
    else:
        return AMLResponse("bad request", 500)
