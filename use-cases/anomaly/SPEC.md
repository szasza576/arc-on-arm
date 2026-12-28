# Anomaly use case: specification

Status: ready for implementation, 2026-12-27, revision 2 (the user's answers applied, simplified for a demo). Branch `usecase/anomaly`.
Readers: the implementers of work packages A (Azure ML side) and B (edge side) and the tester.

This is a **demo**: the simplest workable design, small and readable code, no protection beyond common sense. Items marked **[verify]** are checked against the library or system before relying on them.

## 1. Goal

A LEGO conveyor belt carries LEGO "products" in a loop past a USB camera on the Particle Tachyon. A model trained **only on pictures of good products** returns a heatmap of the deviation from them, so any defect (missing brick, wrong colour, wrong length, shifted brick) is found without labels. The board draws the defects in red on the live video, counts them on a web page with a reset button, and starts/stops the belt (two LEGO motors on a Build HAT) from the same page. The model is trained and quantized in Azure ML and served by an online endpoint with 4 instances on the NPU of the board.

## 2. Scope

In scope:
- A data asset with the 101 rendered training pictures.
- Runbook 1 (training): an Azure ML job based on `anomalib`, the model selectable by job inputs, first model **EfficientAD-S**, a few comparable metrics in MLflow, static-shape ONNX export. A cheap trial run first, the full run later.
- Runbook 2 (quantization): a separate, generic Azure ML job on serverless CPU that converts any computer vision ONNX model to a QNN QDQ model with its own calibration pictures; presets `yolov5` and `anomaly`.
- A scoring script for the QNN execution provider and an endpoint with 4 instances on the board (the old `yolov5-qnn` endpoint is deleted first, user decision).
- Small additions to `use-cases/common` and the anomaly edge app (counting, red drawing, web page, belt start/stop), with tests that run without the physical system.

Out of scope (deliberately):
- Recognising a product on the next lap: the belt is treated as a stream of new products, **every pass of a defect is counted** (user decision).
- Any coupling of the belt to the model: the belt runs from Start until Stop, the exit of the app, or a HAT error (user decision).
- Authentication, TLS and hardening (demo on a trusted LAN, section 10); defect classification, a region of interest, keeping the counter over a restart, an emergency stop.
- Running the jobs and the deployment before the user approves them (the user's plan: the cheap trial run first). Creating the data asset may be done by package A.

## 3. Facts and assumptions

Training pictures:
- `use-cases/anomaly/data/Training_pics/0000.jpg` … `0100.jpg`: 101 renders, 800×480, all good products, no labels, rendered from `use-cases/anomaly/blender/Lego.blend` (Blender 5.2, Cycles, frames 0–100, 24 fps, JPEG quality 90). The scene was imported from `LEGO_Pattern.ldr` (BrickLink Studio source `LEGO_Pattern.io`). The user decided that these pictures are the training set.
- The renders are not camera pictures; after the assembly the model is retrained on real pictures (section 6.3.7).

Board (read-only checks on 2026-12-27):
- Particle Tachyon, QCM6490, Ubuntu 24.04, Docker 29.10.2, Compose v5.8.1, about 1.6 GB RAM free. Port 8080 is free (80 is the AzureML router, 8554/8889 MediaMTX).
- The Build HAT is wired to the 40-pin header (own 8 V supply, not stacked; no RTS/CTS, so hardware flow control stays off, as `buildhat` opens the port):

| Build HAT signal | Header pin | Tachyon | Linux |
|---|---|---|---|
| TX (board → HAT) | 8 | `GPIO_34` = `UART10_TXD` | `/dev/ttyHS2` (`a80000.serial`), `root:dialout` (gid 20) |
| RX (HAT → board) | 10 | `GPIO_35` = `UART10_RXD` | `/dev/ttyHS2` |
| GND | 9 | GND | – |
| RESET | 7 | `GPIO_61` | not used by this design |

Azure (read-only checks on 2026-12-27):
- Resource group `arc-on-arm`, workspace `arconarm`, westeurope, CLI extension `ml` 2.46.0. Computes: only `tachyon-compute` (Arc); serverless compute is available; no container registry (ACR). Endpoint `yolov5-qnn` runs 4 pods and takes all 4 NPU slots; it is deleted before the new deployment.
- Quotas: `Standard NCASv3_T4 Family` 12 vCPU, `standardESv3Family` 20, no low-priority quota. Prices: `Standard_NC4as_T4_v3` 0.658 USD/h, `Standard_E4s_v3` 0.32 USD/h.
- The newest curated PyTorch environment (PyTorch 2.8) is older than anomalib 2.9.1 needs (PyTorch ≥ 2.10), so the job uses a public PyTorch image.

Libraries:
- `anomalib` 2.9.1: `EfficientAd(model_size="small")` trains with batch size 1 and downloads its teacher weights and Imagenette (≈1.5 GB) at train start. In eval mode the torch model returns `anomaly_map`. anomalib's own `to_onnx` keeps a dynamic batch axis and adds boolean post-processor outputs, so the runbook exports its own wrapper (6.3.3).
- `onnxruntime` 1.24.2 `get_qnn_qdq_config()` / `qnn_preprocess_model()`, as used by the current `azureml/model-register/convert-qnn.py`.
- `buildhat` 0.9.0 (Raspberry Pi Foundation): `Hat(device=…)` takes the serial device; `Motor.start(speed)` runs the speed-controlled (PID) mode, −100…100; `MotorPair("A", "B").start(speedl, speedr)`; at interpreter exit it sends `pwm ; coast ; off` to all ports. It resets the HAT through `gpiozero` only when the running firmware has another version; with `GPIOZERO_PIN_FACTORY=mock` that reset touches no GPIO of the Tachyon. It ships the HAT firmware.

Assumptions:
- A1 Motors A and B are speed-controlled motors with encoders (user answer), facing each other: A runs with `+s`, B with `−s`.
- A2 The belt moves along the picture's x axis, right to left as in the renders (configurable direction).
- A3 A job environment with only `image:` (no conda, no build) needs no ACR, and serverless compute can pull Docker Hub images. **[verify]** on the first job.

## 4. Overview

```mermaid
flowchart LR
    subgraph azure["Azure ML workspace arconarm"]
        data[("Data asset<br/>lego-anomaly-good")]
        train["Runbook 1: training<br/>serverless GPU, anomalib"]
        onnx[("Model lego-anomaly-onnx<br/>model.onnx + settings.json")]
        quant["Runbook 2: quantization<br/>serverless CPU, azureml/model-convert"]
        qnn[("Model lego-anomaly-qnn<br/>model.qdq.onnx + settings.json")]
        data --> train --> onnx --> quant --> qnn
        data -->|calibration| quant
    end
    subgraph board["Particle Tachyon (K3s, Azure Arc)"]
        endpoint["Endpoint lego-anomaly<br/>4 instances, QNN EP on the NPU"]
        subgraph app["Container edge-anomaly"]
            pipeline["edge_video pipeline"]
            tracker["DefectTracker"]
            web["Web page :8080"]
            belt["Belt (buildhat)"]
        end
        mediamtx["MediaMTX :8889"]
        hat["Build HAT<br/>/dev/ttyHS2"]
    end
    qnn -->|deployment| endpoint
    camera["USB camera"] --> pipeline
    pipeline <-->|REST, key| endpoint
    pipeline --> tracker --> web
    web --> belt --> hat --> motors["Motors A and B"]
    pipeline -->|RTSP| mediamtx
    browser["Browser"] <--> web
    browser <-->|WebRTC iframe| mediamtx
```

## 5. Directory layout and the shared vs use-case code

```text
azureml/
  model-convert/               # NEW, runbook 2 (generic): convert_qnn.py, presets/, requirements.txt, job.yaml, tests/ [A]
  model-register/convert-qnn.py   # REMOVED: replaced by model-convert with --preset yolov5                   [A]
  azureml-readme.md            # CHANGED: converter commands                                                [A]
use-cases/
  common/                      # shared by every use case                                                   [B]
    edge_video/                #   pipeline; CHANGED: config.py (extra settings), pipeline.py (drawer); NEW web.py
    legohat.py                 #   NEW: Belt on the buildhat library, with a fake driver
    tests/                     #   existing tests + test_web.py + test_legohat.py
  anomaly/
    SPEC.md, README.md
    blender/, data/            # digital twin and renders (existing)
    azureml/                   # use-case Azure ML files                                                    [A]
      data.yaml
      train/                   #   runbook 1: job.yaml, train.py, synth_defects.py, requirements.txt
      quantize/job.yaml        #   runbook 2 with the LEGO assets and the anomaly preset
      scoring/score_anomaly_qnn.py
      deployment/endpoint.yaml, deployment.yaml
      smoke_test.py
      tests/
    anomaly_app/               # edge app: __main__.py, tracker.py, page.html                               [B]
    tests/                     # tracker, app and fake endpoint tests                                       [B]
    Dockerfile, compose.yaml, requirements.txt                                                              [B]
```

The answer to the user's question (how to share the common part and keep the web page and the LEGO control per use case), to be repeated in the README:
- **Shared once** (`use-cases/common/`): camera, workers, endpoint client, H.264 output, statistics, the control thread, a tiny web server, and the belt module (`legohat.py`, reused by AI-factory for the same belt).
- **Per use case**: a Python package `use-cases/<name>/<name>_app/` that plugs four things into the shared pipeline: its **settings** (`parse_args(extra=…)`), its **Controller** (exists today: gets every fresh result), its **drawer** (how results look on the video), and its **web page** (an HTML file plus status and action functions). It never copies common code.
- **Container**: the use-case Dockerfile gets the common code through a named build context (`additional_contexts: common: ../common` in compose), so one `docker compose up --build` builds everything.
- The endpoint answer keeps the YOLOv5 response format, so the shared endpoint client reads the anomaly boxes without a use-case adapter.

---

## 6. Azure ML side (work package A)

All commands are bash (user decision):

```bash
RG=arc-on-arm; WS=arconarm
az extension add --upgrade --yes --name ml
```

### 6.1 Blender export (README step 1, documentation only; the pictures exist)
1. Install Blender 5.2. Optional, only to rebuild the scene: an LDraw importer add-on and the LDraw parts library, then import `blender/LEGO_Pattern.ldr` (the importer used is not recorded in the file).
2. Open `blender/Lego.blend`: Cycles, 800×480 at 100 %, frames 0–100, 24 fps, JPEG quality 90. The belt moves along a NURBS path (action `NurbsPathAction`).
3. Set the output path to `//../data/Training_pics/` (`//` = relative to the `.blend` file; the file contains the Windows path `Training_pics\`).
4. Render → Render Animation (Ctrl+F12), or headless: `blender -b blender/Lego.blend -o //../data/Training_pics/#### -s 0 -e 100 -a`. Result: `0000.jpg` … `0100.jpg`.

### 6.2 Data asset (README step 2)
`use-cases/anomaly/azureml/data.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: lego-anomaly-good
version: "1"
type: uri_folder
path: ../data/Training_pics
description: Rendered pictures of good LEGO products on the belt (Blender, frames 0-100, 800x480).
```

```bash
az ml data create -g $RG -w $WS -f use-cases/anomaly/azureml/data.yaml
```

All pictures in the folder are good ones. Real camera pictures become version 2 (6.3.7).

### 6.3 Runbook 1: training (README step 3)

#### 6.3.1 CLI of `train.py` (also runs locally)

| Option | Default | Meaning |
|---|---|---|
| `--data DIR` | required | folder with good pictures (`jpg`, `jpeg`, `png`); fewer than 10 → exit 2 |
| `--model NAME` | `EfficientAd` | anomalib model class, `getattr(anomalib.models, NAME)`; unknown → exit 2 with the list |
| `--model-args STR` | `model_size=small` | `key=value;key=value`, values parsed with `ast.literal_eval` (fallback: string), passed to the class; `-` = none |
| `--image-size H,W` | `256,256` | model input size |
| `--max-steps N` | `70000` | Lightning `max_steps` (the job YAML starts with the trial value 3000) |
| `--max-minutes N` | `150` | Lightning `max_time`, caps the cost |
| `--threshold-margin M` | `0.25` | margin above the highest good validation score (6.3.4) |
| `--output DIR` | required | output folder, registered as a model |

Exit codes: 0 success, 2 invalid input, 3 export check failed, 1 other errors.

#### 6.3.2 Procedure
1. Collect the pictures; seeded split 70/15/15 % into `train`/`val`/`test` (71/15/15 for the renders).
2. anomalib `Folder` datamodule with the `train` pictures as normal training data and the `val` pictures as the (good-only) validation set; batch size 1 for `EfficientAd`, else up to 32. **[verify]** the datamodule arguments in anomalib 2.9.1.
3. Model with the model arguments, `pre_processor` for the image size, `post_processor=False, evaluator=False, visualizer=False` (the runbook computes the threshold and metrics itself, anomalib's metrics need defective pictures) **[verify]**; `Engine(max_steps, max_time, logger=False)`; `fit()`, then `validate()` (EfficientAD computes its map quantiles there).
4. Export the wrapper (6.3.3), then evaluate the exported `model.onnx` with ONNX Runtime CPU using the post-processing of section 8.3.
5. Write `model.onnx`, `settings.json` (8.2), `metrics.json` and up to 8 overlay PNGs to `--output`; log parameters and metrics to MLflow (experiment `lego-anomaly-train`).

#### 6.3.3 ONNX export
```python
class AnomalyMapOnly(torch.nn.Module):          # illustrative
    def __init__(self, lightning_model):
        super().__init__()
        self.model = lightning_model.model.eval()  # torch model without pre- and post-processor

    def forward(self, x):                          # [1, 3, H, W], RGB, 0..1
        anomaly_map = self.model(x).anomaly_map
        return anomaly_map.reshape(1, 1, *anomaly_map.shape[-2:])
```
`torch.onnx.export(wrapper, torch.rand(1, 3, H, W), "model.onnx", dynamo=True, opset_version=17, input_names=["input"], output_names=["anomaly_map"])` without dynamic shapes. Check (exit 3): one input and one output, all dimensions fixed, ONNX Runtime output equals the torch output within `1e-3 · max|output|` on 3 pictures. Models whose pre-processor has a `Normalize` get it inside the wrapper, so the ONNX input is always RGB 0..1.

#### 6.3.4 Threshold and metrics
On the raw ONNX output `M` (after the blur of 8.3): `low` = median of all `val` map pixels; picture score = max of its map; `threshold = low + (max val picture score − low) · (1 + margin)`. The normalised map `N = clip(0.5 · (M − low) / (threshold − low), 0, 1)` makes 0.5 the decision value for every model.

`synth_defects.py` makes seeded synthetic defects on the `test` pictures to compare models without real defects: recolour a rectangle, erase a rectangle, shift a rectangle by a few pixels (side 3–12 % of the picture).

MLflow metrics (also in `metrics.json`): `good_test_max` (highest normalised score of the held-out good pictures, must stay below 0.5), `synthetic_auroc` (picture AUROC of synthetic defects vs held-out good pictures, a proxy only), `synthetic_recall` (fraction of synthetic defects with score ≥ 0.5), `train_seconds`.

#### 6.3.5 Job and commands
`use-cases/anomaly/azureml/train/job.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
experiment_name: lego-anomaly-train
code: .
command: >-
  pip install --quiet --no-cache-dir -r requirements.txt &&
  python train.py --data ${{inputs.train_data}} --model ${{inputs.model}}
  --model-args "${{inputs.model_args}}" --image-size ${{inputs.image_size}}
  --max-steps ${{inputs.max_steps}} --max-minutes ${{inputs.max_minutes}}
  --output ${{outputs.model}}
inputs:
  train_data:
    type: uri_folder
    path: azureml:lego-anomaly-good@latest
  model: EfficientAd
  model_args: "model_size=small"
  image_size: "256,256"
  max_steps: 3000          # trial run; full run 70000
  max_minutes: 20          # trial run; full run 150
outputs:
  model:
    type: custom_model
environment:
  image: pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
resources:
  instance_type: Standard_NC4as_T4_v3
limits:
  timeout: 2700            # trial run; full run 10800
```

No `compute:` key = serverless. `requirements.txt` pins `anomalib==2.9.1`, `onnxruntime==1.24.2`, `onnx`, `onnxscript`, `mlflow`, `azureml-mlflow` with `==`, like `use-cases/common/requirements.txt`, and must not replace the image's torch.

| Run (user decision: cheap trial first) | Settings | Estimate (confirmed by the first run) | Cap |
|---|---|---|---|
| Trial (YAML defaults) | 3000 steps | ≈ 15 min (start, image pull, pip, Imagenette ≈ 10 min; training ≈ 3–4 min) ≈ **0.15–0.20 USD** | 45 min ≈ 0.50 USD |
| Full | 70 000 steps | ≈ 70–100 min ≈ **0.8–1.1 USD** | 3 h ≈ 2.0 USD |

EfficientAD lowers its learning rate at 95 % of `max_steps`, so the trial is a complete, shorter training.

```bash
# Trial run
JOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $JOB
az ml model create -g $RG -w $WS --name lego-anomaly-onnx --type custom_model \
  --path azureml://jobs/$JOB/outputs/model --tags model=EfficientAd steps=3000
# then quantize (6.4), deploy (6.6), check the user's test picture (6.6) and run the app (7.4)

# Full run, later, when the trial works end to end
JOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.max_steps=70000 inputs.max_minutes=150 limits.timeout=10800 --query name -o tsv)

# Another model, same metrics in the same experiment (PatchCore/PaDiM: add resources.instance_type=Standard_E4s_v3)
az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.model=Stfpm inputs.model_args="backbone=resnet18" inputs.max_steps=10000
```

#### 6.3.6 Model comparison table (for the README, content given by the user)

| Model | Idea | Accuracy* | NPU fit | Notes |
|---|---|---|---|---|
| EfficientAD-S | teacher-student + autoencoder; their difference is the heatmap | ~98–99 % | very good: convolutions only, the heatmap is the only output | fastest of the accurate ones; training also uses ImageNet(ette) pictures |
| STFPM | ResNet18 teacher-student on several layers | ~95–97 % | very good: simple CNN | simplest and safest to quantize, a bit less accurate |
| Reverse Distillation | encoder + reverse decoder, feature difference | ~98–99 % | good: convolutions only | bigger and slower (WideResNet50) |
| PatchCore | stored pretrained features + nearest-neighbour search | ~99 % (best) | partial: backbone on the NPU, kNN on the CPU | learns from very few pictures, but loads the CPU, which is already the bottleneck |
| PaDiM | backbone + a Gaussian per position (Mahalanobis distance) | ~95–97 % | partial: backbone on the NPU, distance on the CPU | simple, memory hungry |
| FastFlow / CFlow | normalizing flow on features | ~98 % | poor: exp/log and the wide value range don't survive quantization | |
| DRAEM / SuperSimpleNet | generate synthetic defects during training, segmentation network | ~97–98 % | convolutions; DRAEM has two big U-Nets | needs no real defects |
| Dinomaly, WinCLIP (ViT/foundation models) | transformer, partly zero-shot | ~99 %+ | poor: attention, softmax and LayerNorm quantize badly on HTP v68 | too heavy for this board |

\*Approximate published image AUROC on MVTec AD. The gap between the renders and the real camera matters much more than these differences. PatchCore and PaDiM can be trained and measured, but this design deploys only single-output heatmap models.

The README adds an empty measurement table to fill in per run: model, `synthetic_auroc`, `good_test_max`, `train_seconds`, quantization `pearson_min`, NPU inference ms (from `smoke_test.py`).

#### 6.3.7 Retraining with real camera pictures (README section)
After the assembly: save 150–300 camera pictures of good products over several laps, upload them as `lego-anomaly-good` version 2, train, quantize with them as calibration pictures, update the deployment (6.6). Pictures of the real system are not committed unless the user decides so.

### 6.4 Runbook 2: quantization (README step 4)

#### 6.4.1 CLI of `azureml/model-convert/convert_qnn.py`

| Option | `yolov5` preset | `anomaly` preset | Meaning |
|---|---|---|---|
| `--model`, `--images`, `--output` | – | – | ONNX file or folder with `model.onnx` (+ `settings.json`); calibration pictures (recursive, none → exit 2); output folder |
| `--preset NAME` | | | `yolov5`, `anomaly` or `none`; explicit options override it |
| `--input-size`, `--resize`, `--scale` | 640, `letterbox` (padding 114), `byte` (0–255) | from `settings.json`: `stretch`, `unit` (0–1) | preprocessing; `--mean`/`--std` optional for other models |
| `--outputs a,b` | the three raw heads | all | graph outputs to keep; unknown name → exit 2 with the list |
| `--activation` | `uint16` | `uint16` | `uint8` or `uint16` |
| `--samples N` | 32 | 0 (= all pictures) | minimum calibration samples; fewer pictures are augmented (crop/flip/brightness, as today) |
| `--perturb F` | 0 | 0.3 | fraction of extra samples with random solid rectangles |

`--perturb` matters for anomaly models: calibrating on good pictures only would clip the output range just above the good values, so a real defect could never exceed the threshold. The rectangles create anomalous values in the calibration set. The `yolov5` preset reproduces today's `convert-qnn.py` (static shape, head cut, letterbox); the old script is removed and `azureml/azureml-readme.md` shows the new command.

#### 6.4.2 Pipeline and comparison
1. Fix the input shape, fold constants with an ORT basic-optimisation session, keep `--outputs` (as the current script does).
2. `qnn_preprocess_model`, `get_qnn_qdq_config(activation_type, weight_type=uint8)`, `quantize()` → `model.qdq.onnx`.
3. Run the float and the quantized model with the ORT CPU EP on the calibration samples: `pearson_min` (lowest correlation of an output over all samples) and, if `settings.json` says `task: anomaly`, `decision_agreement` (fraction of samples with the same anomalous/good decision after 8.3). Log them to MLflow and write them to `settings.json["qnn"]`.
4. Output folder: `model.qdq.onnx`, every `*.json`/`*.txt` of the input folder, `settings.json` with an added `qnn` section (other keys unchanged).

#### 6.4.3 Jobs and commands
`azureml/model-convert/job.yaml` (generic; inputs set with `--set`) has the structure of the training job: `command` = `pip install -r requirements.txt && python convert_qnn.py --model ${{inputs.onnx_model}} --images ${{inputs.calibration_data}} --preset ${{inputs.preset}} --output ${{outputs.model}}`; inputs `onnx_model` (`custom_model`, `azureml:REPLACE_ME@latest`), `calibration_data` (`uri_folder`), `preset` (`none`); output `model` (`custom_model`); `image: python:3.12-slim`; `Standard_E4s_v3`; `timeout: 3600`; experiment `qnn-convert`.

`use-cases/anomaly/azureml/quantize/job.yaml` is the same with `code: ../../../../azureml/model-convert`, `experiment_name: lego-anomaly-quantize`, `azureml:lego-anomaly-onnx@latest`, `azureml:lego-anomaly-good@latest` and `preset: anomaly`. `requirements.txt`: `onnx`, `onnxruntime==1.24.2` (as on the board), `numpy`, `opencv-python-headless`, `mlflow`, `azureml-mlflow`, pinned with `==`. Cost ≈ 10 min ≈ 0.06 USD.

```bash
QJOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/quantize/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $QJOB
az ml model create -g $RG -w $WS --name lego-anomaly-qnn --type custom_model \
  --path azureml://jobs/$QJOB/outputs/model
# any other CV model with its own pictures, e.g. a YOLOv5 float model:
az ml job create -g $RG -w $WS -f azureml/model-convert/job.yaml \
  --set inputs.onnx_model.path=azureml:my-yolo-onnx@latest \
        inputs.calibration_data.path=azureml:my-yolo-pictures@latest inputs.preset=yolov5
# local use: python azureml/model-convert/convert_qnn.py --model DIR --images DIR --preset anomaly --output out/
```

### 6.5 Scoring script
`use-cases/anomaly/azureml/scoring/score_anomaly_qnn.py`, same structure as `azureml/scoring_arm_yolov5_qnn.py`:
- `init()`: finds `settings.json` in `$AZUREML_MODEL_DIR` or its single subfolder; loads `settings["qnn"]["model_file"]` with the QNN EP exactly like the YOLOv5 script (no CPU fallback, burst mode).
- `run()` with `@rawhttp`: GET → 200 `{"status": "ok"}`; POST → decode the first picture of the request (8.1), preprocess per `settings["input"]` (BGR→RGB, resize with `INTER_AREA`, 0..1, NCHW), infer, post-process (8.3), answer (8.1). Invalid JSON, base64 or JPEG → 400 `{"error": "…"}`.
- Pure functions `preprocess()`, `postprocess()` are testable without Azure ML (the tests stub `azureml.contrib.services`).
- Logs one line per 100 requests with the average timings (not one per request).

The environment image `localhost:5000/arm-yolo-env-qnn:1` (FastRPC, inference server, ONNX Runtime + QNN EP, numpy, OpenCV) is model-agnostic and reused unchanged.

### 6.6 Endpoint deployment (README step 5)
`use-cases/anomaly/azureml/deployment/endpoint.yaml`: `name: lego-anomaly`, `compute: azureml:tachyon-compute`, `auth_mode: key` (with the `kubernetesOnlineEndpoint` schema). `use-cases/anomaly/azureml/deployment/deployment.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/kubernetesOnlineDeployment.schema.json
name: qnn
type: kubernetes
endpoint_name: lego-anomaly
model: azureml:lego-anomaly-qnn@latest
environment:
  name: arm-yolo-env-qnn
  version: 1
  image: localhost:5000/arm-yolo-env-qnn:1
code_configuration:
  code: ../scoring
  scoring_script: score_anomaly_qnn.py
instance_type: gpuinstancetype        # the NPU is published as nvidia.com/gpu
scale_settings:                       # instance_count is ignored on Kubernetes
  type: target_utilization
  min_instances: 4
  max_instances: 4
```

```bash
# 1. Free the NPU slots (user decision); wait until no qnn-yolov5-qnn-* pod is left in the namespace default
az ml online-endpoint delete -g $RG -w $WS --name yolov5-qnn --yes
kubectl get pods -n default | grep yolov5-qnn
# 2. Endpoint and deployment
az ml online-endpoint create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/endpoint.yaml
az ml online-deployment create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/deployment.yaml --all-traffic
# 3. Smoke test, also for the user's own test picture (key only in the environment)
URL=$(az ml online-endpoint show -g $RG -w $WS -n lego-anomaly --query scoring_uri -o tsv)
EDGE_ENDPOINT_KEY=$(az ml online-endpoint get-credentials -g $RG -w $WS -n lego-anomaly --query primaryKey -o tsv) \
  python use-cases/anomaly/azureml/smoke_test.py --url $URL --images use-cases/anomaly/data/Training_pics --count 20 --expect-normal
```

`smoke_test.py --url URL --images DIR|FILE [--count N] [--expect-normal]` (standard library only) prints per picture `anomaly_score`, the boxes and the timings, then the averages; `--expect-normal` exits 1 if any picture has a box. The key comes from `EDGE_ENDPOINT_KEY`. For a visual check of a test picture, the app can use it as its source (7.4).

Updating the model (HANDOFF pitfalls): with 4 of 4 NPU slots a rolling update fails with `OutOfQuota`. Scale down first (`az ml online-deployment update -g $RG -w $WS -e lego-anomaly -n qnn --set scale_settings.min_instances=1 scale_settings.max_instances=1`), then `az ml online-deployment update -g $RG -w $WS -f …/deployment.yaml` (back to 4/4, takes the latest model). A changed `instance_type` needs delete and create. QNN graph finalization makes the first start of each instance take tens of seconds.

---

## 7. Edge side (work package B)

### 7.1 Common changes (`use-cases/common/edge_video`)
All additive; `tests/test_edge_video.py` keeps passing unchanged.
- `config.parse_args(argv=None, extra=None)`: `extra(add)` adds use-case options with the same `add()` as today (variable `EDGE_` + upper-case name, e.g. `belt-speed` → `EDGE_BELT_SPEED`).
- `pipeline.run(args, controller=None, drawer=None)` and `Pipeline(…, drawer=None)`: `drawer(frame, detections)` draws in place; default is the module function `draw`, looked up at call time (the existing test monkeypatches it).
- New `web.py`, standard library only: `WebServer(port, page, status, actions)` with `start()` (a `ThreadingHTTPServer` on `0.0.0.0:port` in a daemon thread) and `close()`; `page` is the HTML text, `status()` returns a dict, `actions` maps names to `f(body: dict) -> dict`. Routes: `GET /` → `page` (HTML); `GET /api/status` → `status()` as JSON; `POST /api/<action>` with a JSON object body (empty body = `{}`) → `actions[action](body)` as JSON. Errors as `{"error": "…"}`: unknown path or action 404, invalid JSON 400, `ValueError` from an action 400, `RuntimeError` 409.

### 7.2 Belt (`use-cases/common/legohat.py`)
```python
class Belt:
    def __init__(self, driver="buildhat", serial="/dev/legohat-serial", speed=30): ...
    def start(self, speed=None) -> dict: ...   # A = +s, B = -s; s = default if None else int(speed), clamped to -100..100
    def stop(self) -> dict: ...                # both motors coast
    def status(self) -> dict: ...              # {"state", "speed", "error"}
    def close(self) -> None: ...               # stop; idempotent
```
- Drivers: `buildhat` connects in a background thread (the HAT may need a firmware upload of a few seconds; the video starts at once): `buildhat.Hat(device=serial)`, then `MotorPair("A", "B")`, then `stop()` so the motors start from a known state. `fake` records the calls in memory (tests, development). `none` = no belt control.
- States: `off` (driver `none`), `connecting`, `stopped`, `running`, `error` (message in `error`; restart the app to retry). `start()` raises `ValueError` if the speed is not a number and `RuntimeError` if the state is not `stopped` or `running`; a start while running changes the speed.
- The belt does not depend on inspection results. It stops on Stop, on `close()` (called by the app at exit), and buildhat also stops all motors at interpreter exit.
- `buildhat` is imported only by the `buildhat` driver, so the tests run without it.

### 7.3 The anomaly app (`use-cases/anomaly/anomaly_app/`)

| File | Content |
|---|---|
| `__main__.py` | settings, wiring, `AnomalyController`, red drawer, status and actions |
| `tracker.py` | `DefectTracker` (pure, no I/O) |
| `page.html` | the web page |

`main()`:
```python
args = parse_args(extra=add_settings)          # settings of section 11
tracker = DefectTracker(args.track_direction, args.track_min_hits)
belt = Belt(args.belt_driver, args.belt_serial, args.belt_speed)
web = WebServer(args.web_port, PAGE, status, {"reset": reset, "start": start, "stop": stop})
web.start()
try:
    run(args, AnomalyController(tracker, belt), drawer=draw_defects)
finally:
    web.close()
    belt.close()
```

**Counting (`DefectTracker`).** One defect is visible in many pictures while the belt moves, and the heatmap can flicker. Simple centroid matching along the belt direction:
1. `update(detections, t, moving)` with the boxes of one analysed picture and its `captured_at`.
2. For every pair of track and box: `along = (box.x − track.x) · direction`, `across = |box.y − track.y|` (box centres, relative units). The pair can match if `−0.03 ≤ along ≤ 0.25` and `across ≤ 0.08`. Pairs are assigned greedily by `|box.x − track.x| + across`, each track and box once.
3. A matched track takes the new position, `hits += 1`. When `hits` reaches `min_hits` (3) the track is counted once: `defects += 1`.
4. An unmatched box starts a new track with `hits = 1`.
5. A track not seen for more than 1.0 s is deleted (the defect has left the picture or was a flicker). While the belt is stopped, counted tracks don't expire, so a defect in view is not counted again when the belt restarts; uncounted ones (flickers) still do.
6. `reset()`: `defects = 0`, `since = now`; existing tracks stay counted, so a visible defect is not counted again.

A product that comes back on the next lap left the picture long before, so it starts a new track and is counted again (user decision). The constants (0.03, 0.25, 0.08, 1.0 s) are named constants in `tracker.py`.

**Controller.** `AnomalyController.decide(result)` calls `tracker.update(result.detections, result.captured_at, moving)` with `moving = belt state is "running"` (always `True` with the driver `none`). `stop()` does nothing: the belt is independent of the inspection.

**Drawer.** `draw_defects(frame, detections)`: each box as a red rectangle (BGR `(0, 0, 255)`) with the score in percent.

**Web page and API.** `page.html` (plain HTML and JavaScript, polls `/api/status` every second): the video `<iframe src="http://<location.hostname>:8889/video">`, the defect counter, a Reset button, the belt state, a speed field (prefilled with the setting) and Start/Stop buttons.

| Request | Body | Answer |
|---|---|---|
| `GET /api/status` | – | `{"defects": 3, "since": "2026-12-28T09:58:40Z", "belt": {"state": "running", "speed": 30, "error": null}}` (invented values) |
| `POST /api/reset` | `{}` | status |
| `POST /api/start` | `{}` or `{"speed": 40}` | status; 400 speed not a number; 409 belt not ready |
| `POST /api/stop` | `{}` | status |

### 7.4 Containers and running (README step 6)
`use-cases/anomaly/Dockerfile`: like the common Dockerfile (`python:3.12-slim`, FFmpeg, `USER 1000:1000`), with the build context `use-cases/anomaly` and the named context `common`: `COPY --from=common requirements.txt`, `edge_video/` and `legohat.py`, then `requirements.txt` (`buildhat==0.9.0`) and `anomaly_app/`; `ENV GPIOZERO_PIN_FACTORY=mock` (buildhat would reset the HAT through gpiozero on a firmware mismatch; mock pins touch no Tachyon GPIO); `ENTRYPOINT ["python", "-m", "anomaly_app"]`.

`use-cases/anomaly/compose.yaml`: `mediamtx` as in common (`../common/mediamtx.yml`), and `anomaly` with `build: {context: ., additional_contexts: {common: ../common}}`, `network_mode: host`, devices camera, encoder and `${HAT_SERIAL:-/dev/ttyHS2}:/dev/legohat-serial`, `group_add` video (44) and dialout (20), `EDGE_ENDPOINT_URL` defaulting to `http://127.0.0.1/api/v1/endpoint/lego-anomaly/score`, the settings of section 11 passed through from the shell, a read-only volume `./media:/media` (git-ignored, for test pictures and videos), and the common lines (`cap_drop`, `no-new-privileges`, `mem_limit`, `init: true`, `stop_grace_period: 10s`, `restart: unless-stopped`).

Run on the board, as in the common README:

```bash
ENDPOINT="--resource-group arc-on-arm --workspace-name arconarm --name lego-anomaly"
{
  az ml online-endpoint get-credentials $ENDPOINT --query primaryKey -o tsv
  az ml online-endpoint show $ENDPOINT --query scoring_uri -o tsv
} | ssh particle@<board IP> 'read -r EDGE_ENDPOINT_KEY; read -r EDGE_ENDPOINT_URL
  export EDGE_ENDPOINT_KEY EDGE_ENDPOINT_URL
  cd arc-on-arm/use-cases/anomaly && docker compose up -d --build'
```

- Web page: `http://<board IP>:8080`. Only one of the common and the anomaly compose stacks may run at a time (same camera and ports).
- Test picture check: copy the picture to `use-cases/anomaly/media/` on the board and start with `EDGE_SOURCE=/media/test.jpg`; the defects appear in red on the page.
- Without the belt: `EDGE_BELT_DRIVER=none` (or `fake`).

---

## 8. Shared contract between A and B

### 8.1 Endpoint request and response
Request: the YOLOv5 format, as sent by the common client today: `POST`, `Authorization: Bearer <key>`, body `{"input_data": {"data": ["<base64 JPEG>"]}}`. Only the first picture is analysed.

Response 200: the YOLOv5 format plus one key, so the common parser reads the boxes (invented values):

```json
[
  {
    "boxes": [
      {"box": {"topX": 0.412, "topY": 0.205, "bottomX": 0.518, "bottomY": 0.611}, "label": "defect", "score": 0.83}
    ],
    "anomaly_score": 0.83
  }
]
```
- `box`: relative to the sent picture (0..1); `score`: highest normalised value in the region (0.5–1); `label`: always `defect`; at most `max_regions` boxes sorted by score.
- `anomaly_score`: max of the normalised map (0..1); ≥ 0.5 means anomalous.
- Errors: 400 `{"error": "…"}`; the edge treats any non-200 answer as no result (existing behaviour).

### 8.2 `settings.json`
Written by runbook 1, extended by runbook 2 (adds only `qnn`), read by the scoring script. Example (invented values):

```json
{
  "task": "anomaly",
  "model_file": "model.onnx",
  "input": {"shape": [1, 3, 256, 256], "color": "RGB", "resize": "stretch", "scale": "unit"},
  "output": "anomaly_map",
  "anomaly": {"low": 0.0031, "threshold": 0.4127, "blur_sigma": 2.0, "min_area": 0.0004, "max_regions": 10},
  "training": {"model": "EfficientAd", "model_args": {"model_size": "small"}, "max_steps": 3000},
  "qnn": {"model_file": "model.qdq.onnx", "activation": "uint16", "pearson_min": 0.991, "decision_agreement": 1.0}
}
```

### 8.3 Post-processing (the same in training evaluation, converter comparison and scoring)
1. `M` = model output as an `h×w` float32 array, blurred with `cv2.GaussianBlur(M, (0, 0), blur_sigma)`.
2. `N = clip(0.5 · (M − low) / (threshold − low), 0, 1)`; `anomaly_score = max(N)`.
3. Regions: connected components (8-connectivity) of `N ≥ 0.5` with an area of at least `min_area · h · w`; box = bounding box divided by `(w, h)`; score = max of `N` in the region; the `max_regions` best by score.

## 9. Errors and edge cases

| Situation | Behaviour |
|---|---|
| Endpoint unreachable, busy or failing | Common behaviour: the video continues, the statistics count it; the tracker keeps its tracks; the belt is not affected |
| HAT missing, serial error, no motor on A or B | Belt `error` with the message on the page; video and counting continue; restart the app to retry |
| HAT stays `connecting` | Power-cycle the HAT (its firmware is in RAM) and restart the app (README troubleshooting) |
| Start with a speed that is not a number | 400; a number outside −100..100 is clamped |
| SIGTERM, `docker compose stop`, exception in the pipeline | `belt.close()` in `finally` stops the motors; compose restarts the container after a crash |
| Container killed hard or the board loses power | The motors keep their last speed (accepted for the demo, user on site) |
| Belt stopped with a defect in view | Not counted again when the belt restarts |
| Same product on the next lap | Counted again (user decision) |
| Reset with a defect in view | Counter 0; the visible defect is not counted again |
| Quantized model has an op the NPU does not support | Scoring `init()` fails (no CPU fallback); the deployment log shows the error |
| Rolling update with 4/4 NPU slots | `OutOfQuota`: follow the update procedure of 6.6 |

## 10. Security

Demo on a trusted LAN (user decision): the web page and its API have no authentication and no TLS, so anyone on the LAN can start/stop the belt and reset the counter. The endpoint key stays as today: from the shell into `EDGE_ENDPOINT_KEY`, never in the repo, the image or the logs. The containers follow the common compose file (non-root, `cap_drop: [ALL]`) and get only the camera, the encoder and the HAT serial device. Motors stop at a normal exit, not after a hard kill or a power loss of the board.

## 11. Configuration

New settings of the anomaly app (everything else as in `use-cases/common`, e.g. `EDGE_FPS` = 24, `EDGE_WORKERS` = 4):

| Variable | Default | Meaning |
|---|---|---|
| `EDGE_ENDPOINT_URL` | `http://127.0.0.1/api/v1/endpoint/lego-anomaly/score` (compose) | scoring URI |
| `EDGE_ENDPOINT_KEY` | – | endpoint key, from the shell only |
| `EDGE_WEB_PORT` | 8080 | port of the web page |
| `EDGE_BELT_DRIVER` | `buildhat` | `buildhat`, `fake` or `none` |
| `EDGE_BELT_SERIAL` | `/dev/legohat-serial` | HAT serial device in the container |
| `EDGE_BELT_SPEED` | 30 | default speed −100..100 (sign = direction); A = +s, B = −s |
| `EDGE_TRACK_DIRECTION` | `-1` | belt direction in the picture: `-1` right to left, `1` left to right |
| `EDGE_TRACK_MIN_HITS` | 3 | pictures needed to count a defect |

Compose host variables: `CAMERA` (`/dev/video2`), `ENCODER` (`/dev/video1`), `HAT_SERIAL` (`/dev/ttyHS2`), `VIDEO_GID` (44), `DIALOUT_GID` (20). Azure ML names: data asset `lego-anomaly-good`, models `lego-anomaly-onnx` and `lego-anomaly-qnn`, endpoint `lego-anomaly`, deployment `qnn`.

## 12. Acceptance criteria

All criteria are testable without the belt, camera, HAT or board unless marked **(board)**.

Common (package B)
1. `use-cases/common/tests/test_edge_video.py` passes unchanged.
2. `parse_args(extra=f)` where `f` adds `belt-speed` (int): `EDGE_BELT_SPEED=40` gives 40, `--belt-speed 10` wins, `EDGE_BELT_SPEED=fast` exits 2; without `extra` nothing changes.
3. `Pipeline(drawer=f)` calls `f` once per streamed picture; without `drawer` a monkeypatched `edge_video.pipeline.draw` is used.
4. `WebServer`: `GET /` returns the page, `GET /api/status` the status JSON, `POST /api/reset` calls the action with `{}` and returns its JSON; an unknown action gives 404, an invalid JSON body 400, a `ValueError` 400, a `RuntimeError` 409.
5. `Belt("fake", speed=30)`: `start()` → A +30, B −30; `start(-40)` → A −40, B +40; `start(500)` → A +100, B −100; `start("x")` → `ValueError`, nothing sent; `stop()` → both stop; `close()` stops and can be called twice.
6. `Belt` with a stubbed `buildhat` module: `Hat` is created with `device=EDGE_BELT_SERIAL` before the motors, the motors are stopped once after connecting, the state is `connecting` until then; an exception from `buildhat` gives state `error` with the message and `start()` raises `RuntimeError`.

Anomaly app (package B)
7. Tracker: one defect moving right to left across the picture at 24 fps with 30 % of the pictures missing (seeded) → `defects == 1`.
8. Tracker: 300 pictures with a single-picture box at a random place in every 10th picture → `defects == 0`.
9. Tracker: two defects 0.25 apart along the belt, moving together, 20 % misses each → `defects == 2`.
10. Tracker: a defect passes, leaves, and the same product comes back from the entry side 5 s later → `defects == 2`.
11. Tracker: with `moving=False` one box visible in 40 % of the pictures for 30 s, then the belt moves it out → `defects == 1`; `reset()` while a counted defect is in view → 0, and it is not counted again.
12. Controller: with the fake belt running, no results for 10 s → the belt still runs and received no command (`stop()` sends nothing). `draw_defects` makes the box edges BGR `(0, 0, 255)`.
13. Integration without hardware: the real `Pipeline` with a fake source (synthetic frames of products moving right to left, N of them with a red patch), the endpoint client against `tests/fake_endpoint.py` (marks strongly red pixels as defects, answers per 8.1), a fake publisher, the fake belt and the web server: after one pass `GET /api/status` reports `defects == N`; `POST /api/reset` → 0; `POST /api/start` → the fake belt got A +30, B −30; after the run `belt.close()` was called.
14. The page in a headless browser (Playwright) shows the counter, Reset/Start/Stop work against the app of AC 13, the iframe points to `http://<host>:8889/video`, the console has no errors.
15. The anomaly image builds for `linux/arm64`, `docker compose config` succeeds, and the image contains `GPIOZERO_PIN_FACTORY=mock`.

Azure ML side (package A)
16. `python train.py --data use-cases/anomaly/data/Training_pics --model Stfpm --model-args "backbone=resnet18" --image-size 64,64 --max-steps 5 --output /tmp/out` (CPU) exits 0 and writes `model.onnx` (input `[1, 3, 64, 64]`, one output `[1, 1, 64, 64]`, no dynamic dimension), `settings.json` per 8.2 and `metrics.json` with the four metrics of 6.3.4. `--model Nope` exits 2.
17. With `low = 0.05`, a highest validation score of 0.30 and margin 0.25: `threshold == 0.3625`, and a raw value of 0.3625 normalises to 0.5.
18. Converter, `anomaly` preset, tiny one-output conv model with `settings.json`: `model.qdq.onnx` has QDQ nodes and the static input shape; `settings.json` keeps its keys and gets `qnn` with `pearson_min` and `decision_agreement`. `yolov5` preset on a small YOLO-like model keeps exactly the three raw heads. An unknown `--outputs` name exits 2.
19. For the same settings and picture, the converter's and the scoring script's preprocessing give identical arrays.
20. Scoring functions with a CPU stand-in model whose map has one hot blob: the response parses with the common `parse_response()` into one `defect` box covering the blob, `anomaly_score ≥ 0.5`; a flat map gives no box; invalid base64 gives 400.
21. YAML: the training job has no `compute`, `Standard_NC4as_T4_v3`, defaults 3000 steps / 20 minutes / timeout 2700; the quantization jobs `Standard_E4s_v3`; the deployment `gpuinstancetype` and 4/4 instances.
22. `smoke_test.py` against the fake endpoint prints a score per picture and the averages; `--expect-normal` exits 1 if a picture has a box, else 0; a missing `EDGE_ENDPOINT_KEY` gives a clear message.
23. `use-cases/anomaly/README.md` has steps 1–6 with the commands of this spec, the model table, the measurement table and the directory answer; `azureml/azureml-readme.md` uses `azureml/model-convert`.

Board, after the user's approval **(board)**
24. After 6.6, `smoke_test.py --expect-normal` on 20 training pictures exits 0 with NPU inference < 30 ms on average.
25. With the assembled belt: a broken product passing three times gives 3; Start/Stop move and stop the belt (A and B in opposite directions); `docker compose stop` stops the motors.

## 13. Test approach

| Area | Tests | Needs |
|---|---|---|
| Common (1–6) | pytest, stub HTTP servers, fake driver, stubbed `buildhat` module | Python, numpy, OpenCV |
| Tracker, controller, drawer (7–12) | pure pytest with seeded synthetic box sequences | – |
| Integration and browser (13, 14) | pytest in-process; Playwright | a browser |
| Image (15) | `docker buildx build --platform linux/arm64`, `docker compose config` in the sandbox Docker engine | Docker |
| Training (16, 17) | pytest; a local CPU run with STFPM (slow marker, in a disposable container) | anomalib + torch CPU |
| Converter, scoring (18–20) | pytest with tiny models built with `onnx.helper`; ORT CPU; `azureml.contrib.services` stubbed | onnx, onnxruntime, OpenCV |
| YAML, smoke test, docs (21–23) | pytest loading the YAML; fake endpoint; review | PyYAML |
| Board (24, 25) | manual, after approval | board, Azure |

Commands: `cd use-cases/common && python -m pytest`; `cd use-cases/anomaly && python -m pytest tests azureml/tests` (a `conftest.py` adds `../common` to `sys.path`); `cd azureml/model-convert && python -m pytest`.

## 14. Work packages

The packages run in parallel in their own worktrees from this commit and share only section 8. In `use-cases/anomaly/README.md` each edits only its own sections (`[A]`/`[B]` markers).

- **Package A (Azure ML):** `azureml/model-convert/**` (new), removal of `azureml/model-register/convert-qnn.py`, `azureml/azureml-readme.md`, `use-cases/anomaly/azureml/**` (new), README sections `[A]`, the Anomaly row of the root `README.md`. Azure actions allowed: the data asset; the jobs (trial run first) and the deployment only after the user's approval.
- **Package B (edge):** `use-cases/common/edge_video/{config.py,pipeline.py,web.py}`, `use-cases/common/legohat.py`, `use-cases/common/tests/{test_web.py,test_legohat.py}`, `use-cases/common/README.md`, `use-cases/anomaly/{anomaly_app/**,tests/**,Dockerfile,compose.yaml,requirements.txt,.gitignore}`, README sections `[B]`. No Azure actions, no changes on the board.

## 15. README outline (`use-cases/anomaly/README.md`, short)
Introduction and status **[A]**; How it works (diagram of section 4) **[A]**; Model choice (table of 6.3.6, empty measurement table) **[A]**; Directory structure (section 5) **[B]**; the six steps: 1 Blender export (6.1), 2 data asset (6.2), 3 training with the trial and the full run (6.3), 4 conversion (6.4), 5 endpoint with the `yolov5-qnn` deletion, smoke test, test picture and update (6.6) **[A]**, 6 processing program with wiring, run, test picture, web page, settings and tests (7) **[B]**; retraining with real pictures (6.3.7) **[A]**; troubleshooting: Azure ML **[A]**, edge app and HAT **[B]**.

## 16. Open items
No open questions for the user. To check during the implementation **[verify]**: the anomalib 2.9.1 datamodule and engine arguments (6.3.2); that an image-only job environment needs no ACR (A3); that `buildhat` finds its firmware inside the image and connects through `/dev/legohat-serial`; the exact torch exporter arguments (6.3.3).
