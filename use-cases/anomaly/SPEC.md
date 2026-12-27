# Anomaly use case: specification

Status: ready for implementation, 2026-12-27. Branch `usecase/anomaly`.
Readers: the implementers of work packages A (Azure ML side) and B (edge side), the tester (`kenny-tester`) and the security reviewer (`barbrady-security`).

The key words "must", "should" and "may" are used as in RFC 2119. Everything marked **[verify]** is a fact the implementer checks against the current library or system before relying on it.

## Contents
1. Goal
2. Scope
3. Context, facts and assumptions
4. Overview
5. Directory layout and the shared vs use-case code
6. Azure ML side (data, training runbook, quantization runbook, scoring, environment, deployment)
7. Edge side (common refactor, web server, LEGO HAT, anomaly app, containers)
8. Shared contract (endpoint request/response, `settings.json`)
9. Errors and edge cases
10. Security
11. Configuration reference
12. Acceptance criteria
13. Test approach
14. Work packages
15. README outline
16. Open questions

---

## 1. Goal

A LEGO conveyor belt carries LEGO "products" in a loop. A USB camera on the Particle Tachyon watches it. A model that was trained **only on pictures of good products** finds defective products (missing brick, wrong colour, wrong length, shifted brick, anything else) by unsupervised anomaly detection. The board draws the defects in red on the live video, counts each defect **once** on a web page with a reset button, and starts/stops the belt (two LEGO motors on a Raspberry Pi Build HAT) from the same web page. The model is trained and quantized in Azure ML and served by an Azure ML online endpoint with 4 instances on the NPU of the board.

## 2. Scope

In scope:
- A data asset with the rendered training pictures.
- A training runbook (Azure ML job) based on `anomalib`, model selectable by job inputs, first model **EfficientAD-S**, comparable metrics in MLflow, static-shape ONNX export.
- A quantization runbook (Azure ML job on serverless compute) that generalises `azureml/model-register/convert-qnn.py` for any computer vision ONNX model with its own calibration data asset, keeps YOLOv5 working and measures the quantization error.
- An anomaly scoring script for the QNN execution provider and an online deployment with 4 instances on the Arc cluster (the old `yolov5-qnn` endpoint is deleted at deploy time).
- A small refactor of `use-cases/common/edge_video` with plugin points (result adapter, drawer, web extension, use-case runner), a shared common web server, and a shared LEGO HAT package `use-cases/common/legohat` with a fake.
- The anomaly edge app: region tracking and counting, belt control, red drawing, web panel, container and compose files.
- Everything testable without the physical system (fake HAT, fake endpoint, synthetic video and pictures).

Out of scope (deliberately):
- Product-level segmentation or defect classification. The app marks the anomalous **region** (where the heatmap is hot), not the outline of the whole product, and does not name the defect type.
- Recognising the same defective product again on the next lap of the loop belt. A defect is counted once per pass through the camera view (see Q1).
- Keeping the counter over a restart of the app.
- Running PatchCore or PaDiM on the NPU. The training runbook can train and measure them (float metrics), but their kNN/Mahalanobis part does not fit the NPU and this design does not deploy them.
- In-process inference on the board without the endpoint (HANDOFF recommends it for speed). The requirement is a deployment from Azure ML with 4 instances.
- A hardware emergency stop or a motor watchdog (see section 10, residual risks).
- AutoML (dropped with the user).
- New Azure resources beyond a data asset, jobs, model registrations and the endpoint: no compute cluster, no container registry (ACR), no role assignments.
- Running the training job, the quantization job or the deployment before the user approves them again. The spec contains the exact commands. Creating the data asset and uploading the pictures may be done by package A.
- Renaming the `arm-yolo-env-qnn` image, TLS for the web page, an ingress on K3s.

## 3. Context, facts and assumptions

### 3.1 Existing components

| Path | Role | Change |
|---|---|---|
| `azureml/model-register/convert-qnn.py` | YOLOv5 ONNX → QDQ converter (static shape, head cut, PIL letterbox, uint8/uint16) | becomes a compatibility wrapper of the new converter |
| `azureml/model-register/model-register.py` | downloads AutoML artifacts, RKNN path | unchanged |
| `azureml/scoring_arm_yolov5_qnn.py` | YOLOv5 scoring on the QNN EP, `@rawhttp`, reads `model.qdq.onnx`, `labels.json`, `settings.json` from `$AZUREML_MODEL_DIR/model` | unchanged |
| `azureml/arm-yolo-env-qnn/` | inference image: FastRPC, `azureml-inference-server-http`, `onnxruntime` 1.24.2, `onnxruntime-qnn` 2.8.0, numpy, OpenCV | reused as is (section 6.5) |
| `azureml/deployment-qnn/` | `yolov5-qnn` endpoint/deployment YAML, `gpuinstancetype`, `scale_settings` 4/4 | unchanged; the endpoint is deleted at deploy time |
| `use-cases/common/edge_video/` | camera → workers (REST) → ordered output with boxes → H.264 → MediaMTX; `Controller` with `decide()`/`stop()` | extended, backwards compatible (section 7.1) |
| `use-cases/common/tests/test_edge_video.py` | 30+ tests without camera/endpoint/encoder | must keep passing unchanged |
| `use-cases/common/compose.yaml`, `Dockerfile`, `mediamtx.yml` | board deployment of the pipeline | Dockerfile/requirements extended; `mediamtx.yml` reused |
| `use-cases/anomaly/blender/`, `use-cases/anomaly/data/Training_pics/` | digital twin, 101 renders | read only |

### 3.2 Facts about the training pictures
- `use-cases/anomaly/data/Training_pics/0000.jpg` … `0100.jpg`: 101 renders, 800×480, all good products, no labels. Rendered from `use-cases/anomaly/blender/Lego.blend` (Blender 5.2, Cycles, 800×480 at 100 %, frames 0–100, 24 fps, JPEG quality 90, output path `Training_pics\`). The model was imported with an LDraw importer from `LEGO_Pattern.ldr` (BrickLink Studio source: `LEGO_Pattern.io`). The belt moves along a NURBS path (`NurbsPathAction`); the camera and the world are animated too.
- Measured on the renders: white 1×6 and 1×4 bricks alternate across the belt; the product pattern repeats every **≈440 px** (≈0.55 of the picture width); the products move **≈30 px right-to-left** over the 101 frames, i.e. the pictures cover only ≈7 % of one pattern period. A model trained on them has seen very few product positions. This is a risk for false alarms at other belt positions (Q2).
- The renders are not real camera pictures. The model must be retrained on real camera footage of good products after the assembly (section 6.2.9).

### 3.3 Facts about the board (read-only checks on 2026-12-27)
- Particle Tachyon, QCM6490, Ubuntu 24.04, kernel `6.8.0-1058-particle`, Docker 29.10.2, Compose v5.8.1, buildx 0.39.1. About 1.6 GB RAM available, 8 cores.
- The 40-pin header follows the Raspberry Pi layout, but the GPIO numbers are the QCM6490 ones ([Particle Tachyon I/O](https://developer.particle.io/tachyon/device-details/io)). The wiring in `pinout.txt` (Pi names) maps to:

| Build HAT signal | Header pin | Pi name | Tachyon function | Linux |
|---|---|---|---|---|
| RESET (active low) | 7 | GPIO4 | `GPIO_61` (also the SysCon WAKE input, disabled by default) | `/dev/gpiochip4` (`f100000.pinctrl`, 176 lines), line **61**; unclaimed, set to input by `/usr/bin/gpio.sh` at boot |
| TX (board → HAT) | 8 | GPIO14 TXD | `GPIO_34` = `UART10_TXD` | **`/dev/ttyHS2`** (`a80000.serial`, `qcom,geni-uart`) |
| RX (HAT → board) | 10 | GPIO15 RXD | `GPIO_35` = `UART10_RXD` | `/dev/ttyHS2` |
| GND | 9 | GND | GND | – |
| BOOT0 (not wired) | 15 | GPIO22 | `GPIO_158` | `/dev/gpiochip4` line 158 |

- `pinmux-pins` shows GPIO 32, 33, 34 and 35 in function `qup10`, claimed by `a80000.serial` → `/dev/ttyHS2`. Pins 11 (RTS) and 36 (CTS) belong to the same UART, so hardware flow control **must be off** (the current setting is `-crtscts`). `/dev/ttyMSM0` is the debug console (`agetty`), `/dev/ttyHS1` is another QUP UART, `hci0` uses a third one.
- Permissions: `/dev/ttyHS2` is `root:dialout 0660` (gid **20**); `/dev/gpiochip*` is `root:gpio 0660` (gid **1000**, udev rule `60-gpio.rules`); `/dev/video*` is `root:video` (gid 44). No device needs root or privileged mode.
- The SysCon setting `sys.wake_pin_enable` could not be read (`Failed to get config`); it is assumed to be the documented default (disabled). Driving pin 7 low for the reset pulse is then harmless (assumption A6).
- Free TCP ports: 8080 is free (used: 22, 53, 111, 5000, 6443, 10250, … ; 80 is the AzureML router, 8554/8889/8189 MediaMTX).

### 3.4 Facts about Azure (read-only checks on 2026-12-27)
- Subscription "Sandbox", resource group `arc-on-arm`, westeurope, workspace `arconarm`, CLI extension `ml` 2.46.0.
- Computes: only `tachyon-compute` (Kubernetes/Arc). No compute cluster. Serverless compute is available (public network, no managed VNet).
- The workspace has **no container registry**. Azure ML creates one automatically on the first custom image build ([workspace resources](https://learn.microsoft.com/azure/machine-learning/concept-workspace#associated-resources)). This design avoids image builds (section 6.2.6), so no ACR is created.
- Data assets: none. Models: `lego-yolov5-qnn`. Environments: `arm-yolo-env-qnn` v1 (`localhost:5000/arm-yolo-env-qnn:1`), `AzureML-ACPT-pytorch-1.13-py38-cuda11.7-gpu`. Endpoints: `yolov5-qnn`, whose deployment `qnn` runs **4** pods (`qnn-yolov5-qnn-*` in the namespace `default`), i.e. all 4 NPU slots are taken (HANDOFF still says 3).
- Quotas (dedicated vCPUs): total 20; `Standard NCASv3_T4 Family` **12**; `standardFSv2Family` 16; `standardESv3Family` 20; `standardDSv3Family` 6; all A10/A100 families **0**; `TotalLowPriorityCores` **0** (no spot/low-priority jobs).
- Retail prices westeurope, Linux, pay-as-you-go (Azure Retail Prices API, December 2026): `Standard_NC4as_T4_v3` 0.658 USD/h, `Standard_E4s_v3` 0.32 USD/h, `Standard_D4s_v3` 0.24 USD/h, `Standard_F8s_v2` 0.388 USD/h. Actual billing may differ (agreements, currency).
- The newest curated PyTorch environment in the `azureml` registry is `acpt-pytorch-2.8-cuda12.6` (PyTorch 2.8), older than what anomalib 2.9.1 needs (PyTorch ≥ 2.10).

### 3.5 Facts about the libraries
- `anomalib` 2.9.1 (PyPI, Python ≥ 3.11). `EfficientAd(imagenet_dir="./datasets/imagenette", model_size="small", …)`: training needs `train_batch_size == 1` and no `Normalize` in the pre-processor (ImageNet normalisation is inside the torch model); on train start it downloads the teacher weights (`efficientad_pretrained_weights.zip` from the anomalib GitHub release) into `~/.cache/anomalib/pre_trained` and Imagenette (`imagenette2.tgz`, ≈1.5 GB, from `s3.amazonaws.com/fast-ai-imageclas`) into `imagenet_dir`; the quantiles that normalise its map are computed in `on_validation_start` from the **good** validation images. In eval mode the torch model returns `InferenceBatch(pred_score, anomaly_map)`, `anomaly_map` = `0.5·map_st + 0.5·map_stae`, bilinear-upsampled to the input size.
- anomalib's `ExportMixin.to_onnx` forces `dynamo=True`, `opset_version=14` by default, takes the output names from a probe forward pass of the **whole** module (pre-processor + model + post-processor → `pred_score`, `pred_label`, `anomaly_map`, `pred_mask`), and keeps the **batch axis dynamic** even with `input_size`. The post-processor adds min-max normalisation, thresholds and boolean outputs, which do not fit the NPU. Therefore the runbook exports its own wrapper (section 6.2.4).
- `Folder` datamodule: `normal_dir` only is enough; `test_split_mode=TestSplitMode.SYNTHETIC` can generate a synthetic test set.
- `onnxruntime.quantization.execution_providers.qnn.get_qnn_qdq_config(model, reader, activation_type, weight_type, init_overrides=…)` and `qnn_preprocess_model()` as used by the current converter; `init_overrides` allow per-tensor 16-bit overrides (mixed precision).
- Build HAT: Python library `buildhat` 0.9.0 (MIT, Raspberry Pi Foundation) contains `data/firmware.bin`, `data/signature.bin`, `data/version` (`1737564117`). It is Pi-specific (`gpiozero` for the reset, `/dev/serial0`), so it is used only as the protocol reference and as the source of the firmware files (section 7.3.2).
- `gpiod` 2.6.0 (libgpiod v2 bindings) has manylinux aarch64 wheels for CPython 3.12; `pyserial` 3.5.
- MediaMTX serves an embeddable WebRTC player at `http://<host>:8889/<path>` (`<iframe>`, query parameters `controls`, `muted`, `autoplay`).

### 3.6 Assumptions
- A1 The Build HAT is wired as in `pinout.txt` (RESET, TX, RX, GND only; not stacked on the header) and powered by its own 8 V supply. Its 5 V is not connected to the Tachyon.
- A2 Motors A and B have encoders (LEGO Technic/SPIKE motors), so the speed-controlled mode works. Otherwise `BELT_MODE=pwm` (Q4).
- A3 The belt moves along the picture's x axis, right to left (as in the renders). Both are configurable.
- A4 An image-only ("bring your own container") environment without conda or build context does not trigger an image build, so no ACR is needed. **[verify]** on the first job; fallback in section 6.2.6.
- A5 Docker Hub images (`pytorch/pytorch`, `python`) can be pulled by serverless compute. Fallbacks are named in section 6.2.6.
- A6 Pin 7 (`GPIO_61`) is not used by the SysCon wake feature (default disabled).
- A7 The real camera framing will be adjusted (camera position and `ANOMALY_ROI`) so that the analysed area matches the training pictures.

## 4. Overview

```mermaid
flowchart LR
    subgraph azure["Azure ML workspace arconarm"]
        data[("Data asset<br/>lego-anomaly-good")]
        train["Training runbook<br/>serverless GPU<br/>anomalib"]
        onnx[("Model lego-anomaly-onnx<br/>float ONNX + settings.json")]
        quant["Quantization runbook<br/>serverless CPU<br/>azureml/model-convert"]
        qnn[("Model lego-anomaly-qnn<br/>model.qdq.onnx + settings.json")]
        mlflow[["MLflow metrics"]]
        data --> train --> onnx --> quant --> qnn
        data -->|calibration| quant
        train -.-> mlflow
        quant -.-> mlflow
    end
    subgraph board["Particle Tachyon (K3s, Azure Arc, AzureML extension)"]
        endpoint["Online endpoint lego-anomaly<br/>4 instances, QNN EP on the NPU"]
        subgraph app["Container edge-anomaly"]
            pipeline["edge_video pipeline<br/>camera, workers, H.264"]
            adapter["AnomalyAdapter<br/>ROI crop, response to regions"]
            tracker["DefectTracker<br/>count once"]
            belt["Belt (legohat)"]
            web["Web server :8080"]
        end
        mediamtx["MediaMTX :8889"]
        hat["Build HAT<br/>/dev/ttyHS2, GPIO_61"]
        motors["Motors A and B<br/>opposite directions"]
    end
    camera["USB camera"] --> pipeline
    qnn -->|az ml online-deployment create| endpoint
    pipeline --> adapter
    adapter <-->|REST, key auth| endpoint
    adapter --> tracker
    tracker --> web
    belt --> hat --> motors
    web --> belt
    pipeline -->|RTSP| mediamtx
    browser["Browser on the LAN"] <-->|JSON API, page| web
    browser <-->|WebRTC iframe| mediamtx
```

Flow of one analysed picture:

```mermaid
sequenceDiagram
    participant C as Camera (capture thread)
    participant W as Worker thread
    participant E as Endpoint lego-anomaly
    participant L as Control thread
    participant O as Output thread
    participant B as Browser
    C->>W: picture n (JPEG), captured_at
    W->>W: AnomalyAdapter.build_request: crop ROI, resize, JPEG
    W->>E: POST input_data + options
    E->>E: resize, NPU, normalise map, regions
    E-->>W: boxes + anomaly score (+ heatmap)
    W->>W: AnomalyAdapter.parse_response: map boxes to full frame
    W->>L: LatestResult.publish(Result n)
    L->>L: AnomalyController.decide: tracker.update, belt interlock
    O->>O: after EDGE_VIDEO_DELAY: AnomalyDrawer draws red regions and the counter
    O->>O: H.264 encode, publish to MediaMTX
    B->>B: poll GET /api/status every second
```

## 5. Directory layout and the shared vs use-case code

```text
azureml/
  model-convert/                  # NEW, shared: runbook 2, ONNX -> QNN QDQ for any CV model     [A]
    convert_qnn.py                #   CLI and library entry point
    preprocess.py                 #   letterbox/stretch, scale, mean/std, layout (OpenCV)
    perturb.py                    #   generic rectangle perturbations for calibration/compare
    presets/yolov5.json           #   options that reproduce the old convert-qnn.py
    presets/anomaly.json          #   options for anomalib heatmap models
    requirements.txt
    job.yaml                      #   generic serverless CPU job (paths set with --set)
    tests/
  model-register/
    convert-qnn.py                # CHANGED: thin wrapper with the old CLI -> model-convert       [A]
    model-register.py             # unchanged
  scoring_arm_yolov5_qnn.py       # unchanged
  arm-yolo-env-qnn/               # unchanged, reused by the anomaly deployment
  deployment-qnn/                 # unchanged (yolov5-qnn)
  azureml-readme.md               # CHANGED: converter path and job usage                          [A]
use-cases/
  common/                         # shared by every use case                                       [B]
    edge_video/                   #   pipeline + NEW plugin points, web.py, app.py
    legohat/                      #   NEW: Build HAT driver, fake, Belt, belt web extension
    tests/                        #   existing tests + test_web.py + test_legohat.py
    Dockerfile, compose.yaml, mediamtx.yml, requirements.txt, README.md
  anomaly/
    SPEC.md                       # this file
    README.md                     # use-case guide, steps 1-6 (skeleton committed with the spec) [A][B]
    blender/, data/               # digital twin and renders (existing)
    azureml/                      # use-case specific Azure ML files                               [A]
      data/lego-anomaly-good.yaml
      train/                      #   runbook 1: job.yaml, train.py, synth_defects.py, requirements.txt
      quantize/job.yaml           #   runbook 2 invocation with the LEGO assets and the anomaly preset
      scoring/score_anomaly_qnn.py
      deployment/endpoint.yaml, deployment.yaml
      smoke_test.py
      tests/
    anomaly_app/                  # edge app package (adapter, tracker, controller, drawer, web)   [B]
    tests/                        # edge app tests, synthetic video, end-to-end                    [B]
    Dockerfile, .dockerignore, compose.yaml, compose.fake.yaml, requirements.txt                   [B]
```

The answer to the user's question (how to share the common part and keep the rest modular), to be repeated in the README:

- **Shared once, configured per use case** (`use-cases/common/`): camera, frame rate, ordering, workers, REST client with key and connection handling, H.264 output, statistics, the control loop with its safety stop, the web server (page frame, status API, POST protection, video player), and the LEGO HAT driver with the belt logic.
- **Plugged in per use case** through five small interfaces in `edge_video` (section 7.1): a **result adapter** (what is sent to the endpoint and how its answer becomes `Detection`s), a **Controller** (exists already: decisions and motors), a **drawer** (how results look on the video), **web extensions** (status, JSON actions and an HTML panel), and a **UseCase** class that wires them and adds its own settings. A use case is a Python package next to `common/` plus a Dockerfile and a compose file; it does not copy or fork common code.
- **Container build:** the use-case Dockerfile gets the common code through a BuildKit named build context (`additional_contexts: common: ../common`), so one `docker compose up --build` builds everything and there is no base-image tag to build first. This departs from the "FROM a common base image" proposal on purpose: a local base tag would need a separate, ordered build step on the board.
- Iotrains and AI-factory follow the same pattern (`use-cases/<name>/<name>_app/`). AI-factory reuses `legohat.Belt` and the belt web extension for the same belt.

Departures from the initial proposal: the edge package is `anomaly_app/` (an importable Python package name, mirroring `common/edge_video` + `common/tests`) instead of `app/`; the belt web extension lives in `legohat` because AI-factory needs it too.

---

## 6. Azure ML side (work package A)

Shell variables used by all commands (bash, like `use-cases/common/README.md`; see Q7):

```bash
RG=arc-on-arm; WS=arconarm
az extension add --upgrade --yes --name ml
```

### 6.1 Training pictures and data asset

#### 6.1.1 Blender export (README step 1, documentation only)
The README describes how the existing pictures were made, so that they can be re-rendered:
1. Install Blender 5.2 (the file was saved with it). Optional, only to rebuild the scene: an LDraw importer add-on and the LDraw parts library, then import `blender/LEGO_Pattern.ldr` (the BrickLink Studio source is `LEGO_Pattern.io`). The exact importer used is not recorded in the file; the README names it as unknown.
2. Open `blender/Lego.blend`. Render engine Cycles; Output properties: 800×480, 100 %, frame range 0–100, 24 fps; file format JPEG, quality 90. The scene animates the belt along a NURBS path (action `NurbsPathAction`), the camera and the world.
3. Set the output path to the data folder (the file contains the Windows-relative `Training_pics\`): `//../data/Training_pics/` (Blender's `//` means relative to the `.blend` file).
4. Render → Render Animation (Ctrl+F12), or headless: `blender -b blender/Lego.blend -o //../data/Training_pics/#### -s 0 -e 100 -a`.
5. The result is 101 pictures `0000.jpg`…`0100.jpg`. The README states the coverage limitation from section 3.2 and recommends rendering frames over at least one full product pattern period (Q2).

#### 6.1.2 Data asset (README step 2; may be executed by package A)
File `use-cases/anomaly/azureml/data/lego-anomaly-good.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: lego-anomaly-good
version: "1"
type: uri_folder
path: ../../data/Training_pics
description: Rendered pictures of good LEGO products on the belt (Blender digital twin, frames 0-100, 800x480).
tags:
  source: blender
  content: good-only
```

Commands:

```bash
az ml data create -g $RG -w $WS -f use-cases/anomaly/azureml/data/lego-anomaly-good.yaml
az ml data show -g $RG -w $WS --name lego-anomaly-good --version 1 --query path -o tsv
```

Folder convention understood by the training runbook (so that later versions can add a real test set without a second input):
- Version 1: all pictures in the root folder are good.
- Later versions (real camera): `good/` (required), optional `defect/` (real defective pictures, any file names) and optional `mask/` (PNG masks with the same base name as in `defect/`, white = defect). If `good/` exists, the root pictures are ignored.

Real pictures are uploaded as a new version (`--version 2`, `path:` pointing to the new folder). Pictures of the real system are the user's material and must not be committed to git unless the user decides so.

### 6.2 Training runbook (README step 3; job must not run before approval)

#### 6.2.1 Files
`use-cases/anomaly/azureml/train/`: `job.yaml`, `train.py` (CLI, also runnable locally), `synth_defects.py`, `requirements.txt`.

#### 6.2.2 CLI of `train.py`

| Option | Default | Meaning |
|---|---|---|
| `--data DIR` | required | folder per section 6.1.2 |
| `--model NAME` | `EfficientAd` | anomalib model class name, resolved as `getattr(anomalib.models, NAME)`; unknown → exit 2 with the list of names |
| `--model-args STR` | `model_size=small` | `key=value` pairs separated by `;`, values parsed with `ast.literal_eval` (fallback: string), passed as keyword arguments to the class; `-` means none. Example: `backbone=resnet18;layers=['layer1','layer2','layer3']` |
| `--image-size H,W` | `256,256` | model input size; the pre-processor is `NAME.configure_pre_processor(image_size=(H, W))` |
| `--batch-size N\|auto` | `auto` | `auto`: 1 for `EfficientAd`, otherwise `min(32, number of training pictures)` |
| `--max-steps N` | `70000` | Lightning `max_steps` (anomalib reference for EfficientAD); models that train one epoch (PatchCore, PaDiM) keep their own trainer arguments |
| `--max-minutes N` | `150` | Lightning `max_time`; caps the cost |
| `--val-every N` | `25` | `check_val_every_n_epoch`; a final `engine.validate()` always runs after `fit()` so EfficientAD's quantiles are up to date |
| `--holdout F` | `0.3` | fraction of the good pictures kept out of training, split half/half into `val` (thresholds, EfficientAD quantiles) and `test` (evaluation); seeded |
| `--seed N` | `42` | Lightning `seed_everything`, split and synthetic defects |
| `--augment none\|light` | `none` | `light`: brightness/contrast ±10 %, translation ±2 % (never `Normalize`) |
| `--threshold-quantile Q` | `1.0` | quantile of the validation image scores used for the threshold |
| `--threshold-margin M` | `0.25` | relative margin above that quantile |
| `--blur-sigma S` | `2.0` | Gaussian blur of the map before scores/regions, in model pixels; written to `settings.json` |
| `--synthetic-defects N` | `30` | number of synthetic defective test pictures (section 6.2.5); 0 turns it off |
| `--imagenet-dir DIR` | (empty) | passed as `imagenet_dir` to EfficientAd; empty → `./datasets/imagenette` in the job (downloaded) |
| `--opset N` | `17` | ONNX opset of the export |
| `--accelerator auto\|gpu\|cpu` | `auto` | Lightning accelerator |
| `--output DIR` | required | output folder (registered as a model) |

Exit codes: 0 success, 2 invalid input (no pictures, unknown model, bad arguments), 3 export failure (dynamic dimension, more than one output, ONNX/torch mismatch above tolerance), 1 other errors.

#### 6.2.3 Procedure
1. Collect pictures (`*.jpg`, `*.jpeg`, `*.png`, case-insensitive) per section 6.1.2. Fewer than 10 good pictures → exit 2.
2. Seeded split of the good pictures into `train` / `val` / `test` (default 70 % / 15 % / 15 %: 71/15/15 for the 101 renders). Note in the README: consecutive animation frames are near duplicates, so the held-out metrics are optimistic.
3. Build a `Folder` datamodule with `normal_dir` = the train pictures and `normal_test_dir` = the `val` pictures (symlinked into a temporary folder layout), `test_split_mode` from the directory and `val_split_mode` same as test, so the validation set contains only the good `val` pictures; batch size per 6.2.2. **[verify]** the enum names in anomalib 2.9.1.
4. Instantiate the model with the model arguments, the pre-processor and `post_processor=False, evaluator=False, visualizer=False` (thresholds and metrics are computed by the runbook in step 6; anomalib's own metrics need defective validation pictures, which do not exist) **[verify]** that fit and validate work without them; `Engine(max_steps, max_time, check_val_every_n_epoch, accelerator, default_root_dir=./results, logger=False)`; `engine.fit()`, then `engine.validate()`.
5. Export the ONNX wrapper (6.2.4) and verify it.
6. Evaluate with ONNX Runtime CPU on the exported float model (the same graph that gets quantized), using the scoring post-processing of section 8.3: compute `low` and `threshold` on `val`, metrics on `test`, synthetic defects, and the real test set if present (6.2.5).
7. Write `model.onnx`, `settings.json` (section 8.2), `metrics.json` and `samples/` (up to 8 PNG overlays: test pictures and synthetic defects with the normalised heatmap) to `--output`; log parameters, metrics and the same files as MLflow artifacts.

#### 6.2.4 ONNX export (static shape, one output)
The runbook exports a thin wrapper instead of the anomalib module:

```python
class AnomalyMapOnly(torch.nn.Module):          # illustrative
    def __init__(self, lightning_model, mean=None, std=None):
        super().__init__()
        self.model = lightning_model.model.eval()  # the torch model, without pre- and post-processor
        self.mean, self.std = mean, std            # from a Normalize in the pre-processor, else None

    def forward(self, x):                          # x: [1, 3, H, W], RGB, 0..1
        if self.mean is not None:
            x = (x - self.mean) / self.std
        anomaly_map = self.model(x).anomaly_map
        return anomaly_map.reshape(1, 1, *anomaly_map.shape[-2:])
```

- `torch.onnx.export(wrapper, torch.rand(1, 3, H, W), "model.onnx", dynamo=True, opset_version=--opset, input_names=["input"], output_names=["anomaly_map"])` without `dynamic_shapes`. **[verify]** the exact exporter arguments on the installed torch.
- Checks (exit 3 on failure): `onnx.checker.check_model`; exactly one input `[1, 3, H, W]` and one output `[1, 1, h, w]`, all dimensions are integers (no `dim_param`); ORT CPU output vs torch output on 3 test pictures: `max_abs_diff ≤ 1e-3 · max(|torch output|)` (logged as `export_max_abs_diff`).
- The input contract is written to `settings.json["input"]`: RGB, 0..1, NCHW, `resize: stretch`, `interpolation: area`, `mean`/`std` `null` (the normalisation is inside the graph).
- Why: the whole anomalib module has a dynamic batch axis and boolean/thresholded outputs from the post-processor; the raw map is the only output the NPU needs, and the CPU does the cheap normalisation, which keeps the threshold adjustable without re-quantizing.

#### 6.2.5 Thresholds and metrics
Post-processing is identical to the scoring script (section 8.3). Definitions on raw ONNX outputs `M` (after the blur):
- `low` = median of all `val` map pixels.
- `s_raw(picture)` = max of its map.
- `threshold` = `low + (quantile(s_raw over val, Q) − low) · (1 + M)` with `Q = --threshold-quantile`, `M = --threshold-margin`.
- Normalised map `N = clip(0.5 · (M − low) / (threshold − low), 0, 1)`; picture score = max of `N`; a picture is anomalous if its score ≥ 0.5.

Synthetic defects (`synth_defects.py`, deterministic by seed, applied to `test` pictures, returns picture + binary mask) imitate LEGO defects: (a) recolour a random rectangle (hue shift ≥ 60°), (b) erase a rectangle with the blurred surrounding colour, (c) shift a rectangle by 4–12 px, (d) paste a patch from another place of the picture. Rectangle side 3–12 % of the picture side. Only pixels inside the mask may change.

Metrics logged to MLflow (names fixed so runs compare in one experiment `lego-anomaly-train`) and written to `metrics.json`:

| Metric | Meaning |
|---|---|
| `train_seconds`, `train_steps` | fit duration and steps done |
| `images_train`, `images_val`, `images_test` | split sizes |
| `low_raw`, `threshold_raw` | normalisation values |
| `val_score_max_raw`, `val_score_p95_raw` | spread of the good validation scores |
| `test_score_mean`, `test_score_p95`, `test_score_max` | normalised scores of held-out good pictures |
| `test_good_fpr` | fraction of held-out good pictures with score ≥ 0.5 |
| `synthetic_image_auroc`, `synthetic_pixel_auroc` | AUROC on synthetic defects vs held-out good pictures (proxy, not real accuracy) |
| `synthetic_recall_at_threshold` | fraction of synthetic defects with score ≥ 0.5 |
| `real_image_auroc`, `real_pixel_auroc`, `real_recall_at_threshold`, `real_fpr` | only if `defect/` (and `mask/`) exist |
| `onnx_cpu_latency_ms_p50` | ORT CPU, batch 1, 50 runs after 5 warm-up runs, on the training VM (relative comparison only) |
| `params_millions`, `onnx_size_mb`, `export_max_abs_diff` | model size and export parity |

Parameters logged: model, model arguments, image size, batch size, max steps, seed, holdout, augment, anomalib/torch/onnx versions.

#### 6.2.6 Compute and environment
- **Serverless GPU** `Standard_NC4as_T4_v3` (1× T4 16 GB, 4 vCPU, 28 GB RAM): within the NCASv3_T4 quota (12 vCPU), no cluster to manage and no idle cost. Spot is impossible (low-priority quota 0). If capacity is missing: `Standard_NC8as_T4_v3` (8 vCPU, same quota).
- CPU variant for quick tests of light models (STFPM, PaDiM, PatchCore): `--set resources.instance_type=Standard_E4s_v3 inputs.accelerator=cpu`.
- Cost estimate (to be confirmed by the first run): EfficientAD-S, 70 000 steps at batch 1 on a T4 ≈ 60–90 min + ≈ 5 min start and `pip install` → ≈ 0.8–1.1 USD per run. Hard caps: `--max-minutes 150` and job `limits.timeout: 10800` → at most ≈ 2.2 USD per run.
- **Environment: image only, no build** (A4): `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` (CUDA 12.6 for driver compatibility with the T4 hosts; anomalib needs torch ≥ 2.10), and the job command runs `pip install -r requirements.txt` (pinned versions: `anomalib==2.9.1`, `onnx`, `onnxscript`, `onnxruntime==1.24.2`, `mlflow`, `azureml-mlflow`; the implementer pins exact versions and checks that pip does not replace the image's torch/torchvision). Fallbacks if A4/A5 fail: (1) an MCR base image with the same pip step, (2) a registered environment built from a Dockerfile, which creates an ACR (new resource, needs the user's approval).

#### 6.2.7 Job YAML and commands
`use-cases/anomaly/azureml/train/job.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
experiment_name: lego-anomaly-train
display_name: lego-anomaly-train
code: .
command: >-
  pip install --quiet --no-cache-dir -r requirements.txt &&
  python train.py
  --data ${{inputs.train_data}}
  --model ${{inputs.model}}
  --model-args "${{inputs.model_args}}"
  --image-size ${{inputs.image_size}}
  --max-steps ${{inputs.max_steps}}
  --max-minutes ${{inputs.max_minutes}}
  --holdout ${{inputs.holdout}}
  --seed ${{inputs.seed}}
  --threshold-margin ${{inputs.threshold_margin}}
  --accelerator ${{inputs.accelerator}}
  --output ${{outputs.model}}
inputs:
  train_data:
    type: uri_folder
    path: azureml:lego-anomaly-good@latest
    mode: ro_mount
  model: EfficientAd
  model_args: "model_size=small"
  image_size: "256,256"
  max_steps: 70000
  max_minutes: 150
  holdout: 0.3
  seed: 42
  threshold_margin: 0.25
  accelerator: auto
outputs:
  model:
    type: custom_model
environment:
  image: pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
resources:
  instance_type: Standard_NC4as_T4_v3
  instance_count: 1
limits:
  timeout: 10800
```

No `compute:` key → serverless. Commands for the README (not executed before approval):

```bash
JOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $JOB
# other models, same metrics in the same experiment:
az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.model=Stfpm inputs.model_args="backbone=resnet18" inputs.max_steps=10000
az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.model=Patchcore inputs.model_args="-" resources.instance_type=Standard_E4s_v3 inputs.accelerator=cpu
# register the float model of the chosen run:
az ml model create -g $RG -w $WS --name lego-anomaly-onnx --type custom_model \
  --path azureml://jobs/$JOB/outputs/model --tags model=EfficientAd
```

Models to try (the runbook must not special-case them beyond the batch size): `EfficientAd` (`model_size=small` / `medium`), `Stfpm`, `ReverseDistillation`, `Patchcore`, `Padim`, `Fastflow`, `Draem`, `Supersimplenet`. **[verify]** the class names in `anomalib.models` 2.9.1.

#### 6.2.8 Model comparison table (for the README, content given by the user)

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

\*Approximate published image AUROC on MVTec AD. The gap between the renders and the real camera (sim-to-real) will matter much more than these differences.

The README adds an empty measurement table that the user fills from MLflow and the board: model, `synthetic_image_auroc`, `test_good_fpr`, `train_seconds`, `onnx_cpu_latency_ms_p50`, quantization `pearson_mean`, NPU `inference` ms (from `smoke_test.py`).

#### 6.2.9 Retraining with real camera pictures (README section)
After the assembly: record 150–300 pictures of good products over several laps and lighting conditions with the final camera position (e.g. `ffmpeg` from the camera or a script that saves frames), crop them with the same ROI as the app, upload as `lego-anomaly-good` version 2 (`good/`, plus `defect/` and `mask/` from a few deliberately broken products for real metrics), retrain, quantize with the real pictures as calibration data, update the deployment (6.6.3).

### 6.3 Quantization runbook (README step 4; job must not run before approval)

#### 6.3.1 Files and placement
- Shared, model-agnostic: `azureml/model-convert/` (`convert_qnn.py`, `preprocess.py`, `perturb.py`, `presets/*.json`, `requirements.txt`, `job.yaml`, `tests/`).
- Use-case invocation: `use-cases/anomaly/azureml/quantize/job.yaml` with `code: ../../../../azureml/model-convert` and the LEGO inputs.
- The old `azureml/model-register/convert-qnn.py` stays as a **compatibility wrapper**: same options (`--model`, `--images`, `--img_size`, `--activation`, `--samples`), same output file (`<model>.qdq.onnx` next to the input), implemented by calling the new converter with the `yolov5` preset. `azureml/azureml-readme.md` step 2 points to `azureml/model-convert/` and shows both the local and the job usage.

#### 6.3.2 CLI of `convert_qnn.py`

| Option | `yolov5` preset | `anomaly` preset | Meaning |
|---|---|---|---|
| `--model PATH` | – | – | ONNX file, or a folder containing `model.onnx` (or the file named by `settings.json["model_file"]`) |
| `--images DIR` | – | – | calibration pictures (recursive, jpg/jpeg/png); none → exit 2 |
| `--output DIR` | – | – | output folder; alternatively `--output-file FILE` (used by the wrapper) |
| `--preset NAME` | | | `yolov5`, `anomaly` or `none`; explicit options override the preset |
| `--input-size N\|H,W` | 640 | from `settings.json["input"]` | static input size |
| `--layout` | `NCHW` | `NCHW` | `NCHW` or `NHWC` |
| `--color` | `RGB` | `RGB` | channel order fed to the model |
| `--resize` | `letterbox` | `stretch` | letterbox keeps the aspect ratio with `--pad-value` padding |
| `--pad-value` | 114 | 114 | letterbox padding (0–255) |
| `--interpolation` | `linear` | `area` | OpenCV interpolation, identical to the scoring script |
| `--scale` | `byte` (0–255) | `unit` (0–1) | value range before mean/std |
| `--mean`, `--std` | none | none | per-channel, applied after scaling |
| `--cut` | `yolov5` | `none` | `yolov5`: keep the three raw 5-D heads (today's behaviour); `none`: keep all outputs; `outputs`: keep `--outputs` |
| `--outputs a,b` | – | – | graph outputs to keep with `--cut outputs`; unknown name → exit 2 listing the available names |
| `--activation` | `uint16` | `uint16` | `uint8`, `uint16`, or `mixed` (uint8, graph outputs uint16 via `init_overrides`) |
| `--weight` | `uint8` | `uint8` | weight type |
| `--per-channel` | off | off | per-channel weight quantization |
| `--samples N` | 32 | 0 (= all pictures) | minimum number of calibration samples; fewer pictures are augmented (today's crop/flip/brightness augmentation) |
| `--augment` | on | off | the augmentation above |
| `--perturb F` | 0 | 0.3 | fraction of extra calibration samples with random solid rectangles (`perturb.py`), so that the calibrated output range also covers anomalous values |
| `--output-range-scale K` | 1.0 | 1.0 | widen the calibrated `[rmin, rmax]` of the graph outputs by K via tensor overrides (fallback against saturation) **[verify]** the override keys in ORT 1.24 |
| `--rewrite LIST` | none | `pow2-to-mul` | graph rewrites before quantization; `pow2-to-mul` replaces `Pow(x, 2)` by `Mul(x, x)` |
| `--min-opset N` | 13 | 13 | upgrade lower opsets (MaxPool quantization needs ≥ 12) |
| `--compare` / `--no-compare` | on | on | float vs quantized comparison (6.3.4) |
| `--seed N` | 0 | 0 | augmentation and perturbation seed |

Preprocessing source of truth: if the input folder has `settings.json` with an `input` section (written by the training runbook), it defines the preprocessing; a contradicting explicit option exits 2 unless `--force-input` is given. Without an `input` section (YOLOv5 from AutoML), the preset/options define it.

#### 6.3.3 Pipeline
1. Load; make the input shape static `[1, 3, H, W]` (or NHWC) with `make_input_shape_fixed`; clear `dim_param` of the outputs (as today).
2. Fold shapes/constants with an ORT `ORT_ENABLE_BASIC` session (as today); strict shape inference.
3. Optional rewrites; cut per `--cut`; upgrade the opset to `--min-opset` if lower.
4. `qnn_preprocess_model`; `get_qnn_qdq_config` with the activation/weight types, `init_overrides` for `mixed`, tensor overrides for `--output-range-scale`; `quantize()` → `model.qdq.onnx`.
5. Compare (6.3.4) and write the outputs (6.3.5).

#### 6.3.4 Float vs quantized comparison
Both models run with the ORT CPU EP (the QDQ model is emulated on the CPU; the NPU result can differ slightly, which `smoke_test.py` checks on the board). For every calibration sample (and the perturbed samples), per kept output tensor:
- `pearson` (correlation of the flattened tensors), `mse`, `max_abs_err`, `rel_l2` = ‖q − f‖ / ‖f‖, `saturated_fraction` (fraction of quantized output values equal to the largest or smallest representable value of their quantization parameters).
- Aggregates logged to MLflow as `<output>_<metric>_<mean|min|max>` (e.g. `anomaly_map_pearson_mean`, `anomaly_map_pearson_min`, `anomaly_map_max_abs_err_max`), plus `qdq_ok` = 1 if every `pearson_min ≥ 0.9` (warning only; `--fail-below 0.9` turns it into exit 4).
- If `settings.json["task"] == "anomaly"`: the normalisation of section 8.3 is applied to both outputs and `score_abs_err_mean`, `score_abs_err_max` and `decision_agreement` (fraction of samples with the same anomalous/good decision) are logged too. The formula is duplicated from the scoring script (a few lines) and both are tested against the same examples.

#### 6.3.5 Outputs
`--output DIR` contains `model.qdq.onnx`; every `*.json` and `*.txt` of the input folder (e.g. `labels.json`), with `settings.json` merged: the existing keys stay untouched and a `qnn` section is added (section 8.2); `quantization.json` (all comparison metrics). The float model is not copied (it stays in its own registered model) unless `--keep-float`. Exit codes: 0, 2 invalid input, 3 graph error (heads not found, cut failed), 4 `--fail-below` not met.

#### 6.3.6 Jobs and commands
`azureml/model-convert/job.yaml` (generic; paths are given with `--set`):

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
experiment_name: qnn-convert
display_name: onnx-to-qnn
code: .
command: >-
  pip install --quiet --no-cache-dir -r requirements.txt &&
  python convert_qnn.py
  --model ${{inputs.onnx_model}}
  --images ${{inputs.calibration_data}}
  --preset ${{inputs.preset}}
  --output ${{outputs.model}}
  ${{inputs.extra_args}}
inputs:
  onnx_model:
    type: custom_model
    path: azureml:REPLACE_ME@latest
  calibration_data:
    type: uri_folder
    path: azureml:REPLACE_ME@latest
  preset: none
  extra_args: "--seed 0"        # free-form extra options, e.g. "--input-size 320,192 --activation mixed"
outputs:
  model:
    type: custom_model
environment:
  image: python:3.12-slim
resources:
  instance_type: Standard_E4s_v3
  instance_count: 1
limits:
  timeout: 3600
```

`use-cases/anomaly/azureml/quantize/job.yaml` is the same with `code: ../../../../azureml/model-convert`, `experiment_name: lego-anomaly-quantize`, `onnx_model` = `azureml:lego-anomaly-onnx@latest`, `calibration_data` = `azureml:lego-anomaly-good@latest`, `preset: anomaly`. `requirements.txt` pins `onnx==1.23.2`, `onnxruntime==1.24.2` (same as the board), `numpy`, `opencv-python-headless`, `mlflow`, `azureml-mlflow`. Cost: `Standard_E4s_v3` for ≈ 10 min ≈ 0.06 USD.

```bash
QJOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/quantize/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $QJOB
az ml model create -g $RG -w $WS --name lego-anomaly-qnn --type custom_model \
  --path azureml://jobs/$QJOB/outputs/model
# another CV model with its own data, e.g. a registered YOLOv5 float model:
az ml job create -g $RG -w $WS -f azureml/model-convert/job.yaml \
  --set inputs.onnx_model.path=azureml:my-yolo-onnx@latest \
        inputs.calibration_data.path=azureml:my-yolo-pictures@latest inputs.preset=yolov5
```

Local use (any machine with Python 3.12): `pip install -r azureml/model-convert/requirements.txt` and `python azureml/model-convert/convert_qnn.py --model DIR --images DIR --preset anomaly --output out/`.

### 6.4 Scoring script

File `use-cases/anomaly/azureml/scoring/score_anomaly_qnn.py` (the folder contains nothing else that is not needed at runtime). Structure:
- Pure functions without Azure ML imports (testable): `find_model_dir(root)`, `load_settings(dir)`, `preprocess(jpeg_bytes, settings) -> (tensor, picture_size)`, `postprocess(anomaly_map, settings, options) -> dict`, `encode_heatmap(normalised_map, size) -> dict`, `handle(body_bytes) -> (status, dict)`.
- `init()`: `find_model_dir($AZUREML_MODEL_DIR)` returns the folder that contains `settings.json` (the root itself, or its single subfolder that has one; otherwise `RuntimeError`); loads `settings["qnn"]["model_file"]` (default `model.qdq.onnx`) with the QNN EP exactly like `load_model()` of the YOLOv5 script (register the EP library, `session.disable_cpu_ep_fallback=1`, `htp_performance_mode=burst`, `htp_graph_finalization_optimization_mode=3`); checks that the model input shape equals `settings["input"]["shape"]`.
- `run(request)` with `@rawhttp`: GET → 200 `{"status": "ok", "model": …}`; POST → `handle()`; other methods → 405.
- Preprocessing per `settings["input"]` (section 8.2): decode with `cv2.imdecode`, BGR→RGB if `color == "RGB"`, resize/letterbox with the given interpolation, scale, optional mean/std, layout, `float32`.
- Post-processing per section 8.3 on the model output, response per section 8.1.
- Limits: request body ≤ 4 MB, decoded picture ≤ 4096×4096; violations → 400. Errors never echo the request body.
- Logging: one line per 100 requests with average preprocess/inference/postprocess ms (the YOLOv5 script prints every request; at 15–24 requests/s that floods the log).

### 6.5 Environment image
`localhost:5000/arm-yolo-env-qnn:1` contains only generic packages (FastRPC, inference server, ONNX Runtime, QNN EP, numpy, OpenCV). The anomaly deployment **reuses it unchanged** under the same environment name and version (identical inline definition, idempotent). Renaming it to a generic name is out of scope (it would need a rebuild and a re-registration for no functional gain); the README notes that the image is model-agnostic.

### 6.6 Endpoint and deployment (README step 5; must not run before approval)

#### 6.6.1 YAML
`use-cases/anomaly/azureml/deployment/endpoint.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/kubernetesOnlineEndpoint.schema.json
name: lego-anomaly
compute: azureml:tachyon-compute
auth_mode: key
```

`use-cases/anomaly/azureml/deployment/deployment.yaml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/kubernetesOnlineDeployment.schema.json
name: qnn
type: kubernetes
endpoint_name: lego-anomaly
model: azureml:lego-anomaly-qnn@latest
environment:
  name: arm-yolo-env-qnn
  version: 1
  image: localhost:5000/arm-yolo-env-qnn:1   # model-agnostic despite its name
code_configuration:
  code: ../scoring
  scoring_script: score_anomaly_qnn.py
instance_type: gpuinstancetype               # the NPU is published as nvidia.com/gpu
# "instance_count" is ignored on Kubernetes, the autoscaler limits decide
scale_settings:
  type: target_utilization
  min_instances: 4
  max_instances: 4
```

#### 6.6.2 First deployment
```bash
# 1. Free the NPU slots: delete the old endpoint (the model lego-yolov5-qnn and its environment stay registered)
az ml online-endpoint delete -g $RG -w $WS --name yolov5-qnn --yes
#    wait until no yolov5-qnn pod is left (namespace default, names qnn-yolov5-qnn-*), otherwise the new pods get OutOfQuota
kubectl get pods -n default | grep yolov5-qnn
# 2. The environment image already exists on the board (localhost:5000/arm-yolo-env-qnn:1);
#    if not, build and push it as described in azureml/azureml-readme.md
# 3. Endpoint and deployment
az ml online-endpoint create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/endpoint.yaml
az ml online-deployment create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/deployment.yaml --all-traffic
az ml online-endpoint show -g $RG -w $WS -n lego-anomaly --query scoring_uri -o tsv
# 4. Smoke test from any machine on the LAN (key from the shell, never from a file)
EDGE_ENDPOINT_KEY=$(az ml online-endpoint get-credentials -g $RG -w $WS -n lego-anomaly --query primaryKey -o tsv) \
  python use-cases/anomaly/azureml/smoke_test.py \
    --url http://192.168.0.220/api/v1/endpoint/lego-anomaly/score \
    --images use-cases/anomaly/data/Training_pics --count 20 --expect-normal
```

`smoke_test.py` sends pictures with the contract request (section 8.1), prints per picture the score, the number of regions and `timing_ms`, prints averages, and with `--expect-normal` exits 1 if any picture is anomalous. It reads the key only from `EDGE_ENDPOINT_KEY`.

#### 6.6.3 Updating the model (pitfalls from HANDOFF)
- A rolling update needs extra NPU slots, which causes `OutOfQuota` with 4 of 4 slots used. Procedure: scale down to 1 (`az ml online-deployment update -g $RG -w $WS -e lego-anomaly -n qnn --set scale_settings.min_instances=1 scale_settings.max_instances=1`), then `az ml online-deployment update -f deployment.yaml` (resolves `@latest`, back to 4/4). **[verify]** that `--set` on `scale_settings` works with the Kubernetes deployment; otherwise delete and re-create the deployment.
- `instance_count` is ignored: only `scale_settings.min_instances`/`max_instances` count.
- A changed `instance_type` is silently ignored by `update`: delete and re-create the deployment.
- The storage initializer image must be present on the board (azureml-readme).
- First start: QNN graph finalization runs in `init()` for each instance (tens of seconds).

---

## 7. Edge side (work package B)

### 7.1 Common refactor: plugin points in `edge_video`
All changes are additive. The existing tests in `use-cases/common/tests/test_edge_video.py` must pass **without modification**; new tests are added in new functions or files.

#### 7.1.1 Settings (`config.py`)
`parse_args(argv=None, extra=None, defaults=None) -> argparse.Namespace`
- `extra`: callable `extra(add)`. `add(name, default, help_text, type_=str, env=None, **kwargs)` has the same behaviour as today's inner `add`; `env` overrides the variable name (default `EDGE_` + upper-case name). Use cases name their variables with their own prefixes (`ANOMALY_*`, `BELT_*`, `LEGOHAT_*`).
- `defaults`: dict that overrides the defaults of common options (e.g. `{"endpoint-url": …, "fps": 15}`); environment variables and the command line still win.
- New common options: `web-host` (`0.0.0.0`), `web-port` (`0` = no web server, so `python -m edge_video` behaves as today), `web-video-url` (`http://{host}:8889/video`; `{host}` is replaced in the browser with `location.hostname`), `web-allowed-origins` (empty; comma-separated extra origins). The web token comes only from `EDGE_WEB_TOKEN` (not a command line option, like the endpoint key). Validation: port 0–65535.

#### 7.1.2 Result adapter (`detector.py`)
```python
class Detections(list):                     # list[Detection] plus use-case data
    def __init__(self, items=(), extra=None):
        super().__init__(items)
        self.extra = extra or {}

class ResponseAdapter(Protocol):
    def build_request(self, frame: np.ndarray, size: int) -> bytes: ...
    def parse_response(self, body: bytes) -> list[Detection]: ...   # may return Detections; raises ValueError/KeyError/TypeError/IndexError on bad data

class YoloAdapter:                          # today's behaviour, uses build_request()/parse_response() of the module
    def __init__(self, confidence: float, iou: float): ...
```
- `EndpointDetector(url, key, timeout, size, confidence, iou, adapter=None)`: `adapter=None` → `YoloAdapter(confidence, iou)`. HTTP, key, connection reuse, status/exception mapping to `DetectorUnavailable` stay in common.
- `open_detector(args, adapter=None)`.
- The module-level `build_request()` and `parse_response()` stay (tests import them).

#### 7.1.3 Drawer and statistics (`pipeline.py`)
- `Pipeline(args, controller, source=None, detector=None, publisher=None, drawer=None)`. `drawer(frame, detections)` draws in place. Default: the module function `draw`, looked up **at call time** (the existing test monkeypatches `edge_video.pipeline.draw`).
- `Stats.snapshot() -> dict` returns the values of the last report: `captured_fps`, `streamed_fps`, `lost`, `delay_ms`, `analysed_fps`, `answer_ms`, `busy`, `late`, `failed`, `cpu_cores`, `updated` (ISO time); plus `Pipeline.status() -> dict` = snapshot + `endpoint_error` (current `detector_error`, `null` when it works). Thread-safe.

#### 7.1.4 Web server (`web.py`, new)
- `WebServer(host, port, title, status, extensions, token, video_url, allowed_origins)`: stdlib `ThreadingHTTPServer` in a daemon thread (no new dependency), `start()`, `close()`.
- `WebExtension` protocol:

```python
class WebExtension(Protocol):
    name: str                                             # status key and URL prefix /api/<name>/
    def status(self) -> dict: ...                         # JSON-serialisable, fast, thread-safe
    def actions(self) -> dict[str, Callable[[dict], dict]]: ...   # POST /api/<name>/<action>, JSON in/out
    def panel(self) -> str: ...                           # static HTML fragment, no inline script

class WebError(Exception):                                # raised by actions
    def __init__(self, status: int, message: str): ...
```
- Routes: `GET /` (page), `GET /api/status`, `GET /healthz` (`ok`), `POST /api/<name>/<action>`. Status JSON: `{"title", "time", "pipeline": Pipeline.status(), "<name>": extension.status(), …}`.
- The page (one HTML string in `web.py`, plain JavaScript, no external resources): title, the video `<iframe>` (src from `web-video-url`), generic pipeline figures, then each extension's panel. Panels are declarative: `data-status="belt.state"` elements get the value as `textContent`; `data-status-class="belt.state"` gets `state-<value>` as CSS class; `<button data-action="belt/start" data-confirm="…">` posts `{}` as JSON. The script polls `/api/status` every 1 s, never uses `innerHTML` for status values, and asks for the token in a field when a POST gets 401 (kept in `sessionStorage`, sent as `Authorization: Bearer`).
- Request protection: section 10.
- `run()` / `app.main()` start the server if `args.web_port > 0`.

#### 7.1.5 Use-case runner (`app.py`, new)
```python
class UseCase:
    name = "edge"
    title = "Edge video"
    def add_arguments(self, add) -> None: ...      # extra settings
    def defaults(self) -> dict: return {}          # overridden common defaults
    def setup(self, args) -> None: ...             # e.g. open the LEGO HAT in the background
    def adapter(self, args): return None           # ResponseAdapter or None (YOLOv5)
    def controller(self, args) -> Controller: return LogController()
    def drawer(self, args): return None
    def web_extensions(self, args) -> list: return []
    def close(self) -> None: ...                   # always called at the end: motors to a safe state

def main(use_case: UseCase, argv=None) -> None:
    """parse_args(extra, defaults) -> setup -> Pipeline -> WebServer -> signals -> run;
    finally: web.close(), use_case.close() (also after exceptions); re-raises the pipeline failure."""
```
`python -m edge_video` keeps calling `run(parse_args())`.

### 7.2 Web API of the anomaly app

| Method, path | Body | Success | Errors |
|---|---|---|---|
| `GET /` | – | 200 HTML | – |
| `GET /api/status` | – | 200 JSON (example below) | – |
| `GET /healthz` | – | 200 `ok` | – |
| `POST /api/anomaly/reset` | `{}` | 200 `{"defects": 0, "since": "…"}` | 401, 403, 413, 415 |
| `POST /api/belt/start` | `{}` or `{"speed": 40}` | 200 belt status | 400 speed outside ±`BELT_MAX_SPEED` or not an integer; 409 `initialising`; 503 `disabled` or `fault` (message says why) |
| `POST /api/belt/stop` | `{}` | 200 belt status | 503 `disabled` |

Status example (invented values):

```json
{
  "title": "LEGO anomaly detection",
  "time": "2026-12-28T10:15:02Z",
  "pipeline": {"captured_fps": 15.0, "streamed_fps": 15.0, "lost": 0, "delay_ms": 251, "analysed_fps": 14.9,
               "answer_ms": 61, "busy": 0, "late": 0, "failed": 0, "cpu_cores": 0.8,
               "updated": "2026-12-28T10:15:00Z", "endpoint_error": null},
  "anomaly": {"defects": 3, "since": "2026-12-28T09:58:40Z", "visible": 1, "image_score": 0.71,
              "last_defect_at": "2026-12-28T10:14:51Z",
              "recent": [{"id": 12, "at": "2026-12-28T10:14:51Z", "score": 0.83}]},
  "belt": {"state": "running", "desired": "running", "speed": 30, "reason": null, "driver": "buildhat"}
}
```

### 7.3 LEGO HAT package `use-cases/common/legohat/`

#### 7.3.1 API
```python
PORTS = {"A": 0, "B": 1, "C": 2, "D": 3}

class HatError(Exception): ...

class Hat(Protocol):
    name: str                                   # "buildhat", "fake"
    def open(self) -> None: ...                 # blocking: reset, firmware, port list; raises HatError
    def devices(self) -> dict[str, int | None]: ...   # port -> device type id, None = nothing connected
    def run_speed(self, port: str, speed: int) -> None: ...   # -100..100, speed-controlled (PID)
    def run_pwm(self, port: str, power: float) -> None: ...   # -1..1, open loop
    def coast(self, port: str) -> None: ...
    def close(self) -> None: ...                # coast + off on all ports, close the serial port; idempotent

class BuildHat(Hat): ...                        # real driver (7.3.2)
class FakeHat(Hat): ...                         # in memory: commands: list[str], fail_next: Exception | None, devices

def add_arguments(add) -> None: ...             # LEGOHAT_* and BELT_* settings (section 11)
def open_hat(args) -> Hat: ...                  # by LEGOHAT_DRIVER: buildhat | fake | none (-> None)

class Belt: ...                                 # 7.3.3
class BeltWebExtension: ...                     # name "belt", actions start/stop, panel
```
`legohat` does not import `edge_video` (the web extension follows the protocol by duck typing), so other projects can use it alone.

#### 7.3.2 Build HAT driver (protocol subset)
Reference: `buildhat` 0.9.0 (`serinterface.py`, `motors.py`, `devices.py`). The driver re-implements only what the belt needs:
- Serial: `LEGOHAT_SERIAL`, 115200 baud, 8N1, `rtscts=False`, `xonxoff=False`, timeout 1 s. Lines end with `\r`; responses are read line by line.
- Detection: send `version\r` up to 5 times. `Firmware version: <n> …` → firmware running (compare `<n>` with the `version` file); `BuildHAT bootloader version …` → bootloader.
- Reset (needed when the firmware version differs or nothing answers): libgpiod v2 (`gpiod` 2.x) request of `LEGOHAT_RESET_LINE` on `LEGOHAT_GPIO_CHIP` as output; if `LEGOHAT_BOOT0_LINE` is set, drive it low first; reset low 10 ms, high, wait 10 ms, release the lines, wait 0.5 s. **[verify]** the `gpiod.request_lines` API.
- Firmware upload (bootloader): `clear\r` → wait for prompt `BHBL>`; `load <len> <checksum>\r`, wait 0.1 s, `\x02` + firmware bytes + `\x03\r` → prompt; `signature <len>\r`, wait 0.1 s, `\x02` + signature + `\x03\r` → prompt; `reboot\r` → wait for `Done initialising ports` (timeout 10 s). The checksum: `u = 1; for each byte b: u = ((u << 1) ^ 0x1d872b41 if u & 0x80000000 else u << 1); u = (u ^ b) & 0xFFFFFFFF`.
- Firmware files: `LEGOHAT_FIRMWARE_DIR`, default = the `data` folder of the installed `buildhat` distribution, located **without importing** the package (its `__init__` imports `gpiozero`, which is not installed): `importlib.metadata.distribution("buildhat").locate_file("buildhat/data")`. The image installs `buildhat==0.9.0` with `pip install --no-deps` (MIT; firmware not copied into the repo).
- After start: `port 0 ; select ; port 1 ; select ; port 2 ; select ; port 3 ; select ; echo 0\r`, then `list\r` and parse the port lines into `devices()`. Missing motor on a belt port → `HatError("no motor on port A")`.
- Motor set-up (once per port): `port N ; combi 0 1 0 2 0 3 0\r` (type id 38: `combi 0 1 0 2 0\r`), `port N ; port_plimit <LEGOHAT_PLIMIT>\r`, `port N ; pwmparams 0.65 0.01\r`.
- `run_speed`: `port N ; select 0 ; selrate 10 ; pid N 0 0 s1 1 0 0.003 0.01 0 100 0.01 ; set <speed>\r`; a later change of speed only sends `port N ; set <speed>\r`.
- `run_pwm`: `port N ; pwm ; set <power>\r`. `coast`: `port N ; coast\r`. `close`: `port N ; pwm ; coast ; off\r` for every port, then close.
- One lock around every serial write/read sequence; the input buffer is drained before each command.

#### 7.3.3 Belt
```python
class Belt:
    def __init__(self, hat_factory, motor_a="A", motor_b="B", speed=30, b_reversed=True,
                 mode="speed", stop_on_stale=True, max_speed=100): ...
    def start(self, speed: int | None = None) -> dict: ...
    def stop(self) -> dict: ...
    def pause(self, reason: str) -> None: ...     # motors off, the desired state stays "running"
    def resume(self) -> None: ...                 # back to running if desired and not stopped
    def status(self) -> dict: ...                 # {"state", "desired", "speed", "reason", "driver"}
    def close(self) -> None: ...                  # stop, then hat.close(); idempotent
```
- **Opposite directions:** motor A gets `+s`, motor B gets `−s` when `b_reversed` (the motors face each other); the sign of `s` sets the belt direction. Speed `s` from `BELT_SPEED`, or from the start request within ±`max_speed`. `mode="speed"` uses `run_speed(port, ±s)`, `mode="pwm"` uses `run_pwm(port, ±s/100)`.
- `hat_factory()` runs in a background thread at start (firmware upload takes several seconds); the video starts at once.

```mermaid
stateDiagram-v2
    [*] --> disabled: BELT_ENABLED=false or LEGOHAT_DRIVER=none
    [*] --> initialising
    initialising --> stopped: HAT ready
    initialising --> fault: HatError
    stopped --> running: start, inspection fresh
    stopped --> paused: start, inspection stale and stop_on_stale
    running --> paused: no fresh result for EDGE_CONTROL_MAX_AGE
    paused --> running: fresh result
    running --> stopped: stop
    paused --> stopped: stop
    running --> fault: serial error
    paused --> fault: serial error
    fault --> initialising: start (one new attempt)
    stopped --> [*]: close (coast, off)
    running --> [*]: close (coast, off)
    paused --> [*]: close (coast, off)
    fault --> [*]: close
```

- Thread safety: one lock; `start`/`stop` come from web threads, `pause`/`resume` from the control thread, `close` from the main thread.
- Errors from the HAT never propagate into the pipeline; they set `fault` with the message in `reason` and are logged once per change.

#### 7.3.4 Container access to the HAT
- Devices: host `${HAT_SERIAL:-/dev/ttyHS2}` → `/dev/legohat-serial`, host `${HAT_GPIOCHIP:-/dev/gpiochip4}` → `/dev/legohat-gpiochip` (same pattern as `CAMERA` → `/dev/video-camera`).
- Groups: `group_add: ["${VIDEO_GID:-44}", "${DIALOUT_GID:-20}", "${GPIO_GID:-1000}"]`. The container keeps running as uid 1000, `cap_drop: [ALL]`, `no-new-privileges`, no privileged mode.
- Line numbers and chip can change with a kernel update: the README tells how to check them (`sudo gpiodetect` → label `f100000.pinctrl`; `ls -l /sys/class/tty/ttyHS2/device` → `a80000.serial`).

### 7.4 The anomaly app `use-cases/anomaly/anomaly_app/`

| Module | Content |
|---|---|
| `__main__.py` | `edge_video.app.main(AnomalyUseCase())` |
| `usecase.py` | `AnomalyUseCase`: settings, defaults, wiring, `close()` stops the belt |
| `adapter.py` | `AnomalyAdapter` (ResponseAdapter) |
| `tracker.py` | `DefectTracker`, `TrackerConfig`, snapshot dataclasses (pure, no I/O) |
| `controller.py` | `AnomalyController` (Controller): tracker update + belt interlock |
| `drawer.py` | `AnomalyDrawer` |
| `web.py` | `AnomalyWebExtension` (name `anomaly`, action `reset`, panel) |
| `fake_endpoint.py` | development endpoint that speaks the contract (7.4.6) |

#### 7.4.1 Defaults of the anomaly app (overriding common defaults)
`endpoint-url` `http://127.0.0.1/api/v1/endpoint/lego-anomaly/score`, `endpoint-size` 512, `fps` 15 (100 % own answers and 0.9 core in the common measurements; less heat, Q10), `control-max-age` 2.0, `iou` 0 (the tracker merges regions), `web-port` 8080.

#### 7.4.2 Adapter
- `build_request(frame, size)`: crop `ANOMALY_ROI` (`x,y,w,h` relative, default `0,0,1,1`), resize so the longer side is ≤ `size` (INTER_AREA), JPEG quality 90, body per section 8.1 with `options` = `{"threshold_scale": ANOMALY_THRESHOLD_SCALE}` plus `"heatmap": true, "heatmap_size": ANOMALY_HEATMAP_SIZE` only if `ANOMALY_OVERLAY=heatmap`.
- `parse_response(body)`: boxes relative to the crop → full-frame coordinates `x = roi.x + x_crop · roi.w`, `y = roi.y + y_crop · roi.h`; `Detection(label="defect", score, …)` filtered by `EDGE_CONFIDENCE`; returns `Detections` with `extra = {"score": anomaly.score, "anomalous": …, "heatmap": uint8 array or None, "roi": (x, y, w, h)}`. A response without the `anomaly` key (plain YOLO-like boxes) is accepted with an empty `extra`. Invalid data raises (→ `DetectorUnavailable` in common).

#### 7.4.3 Defect tracking and counting
Problem: the belt moves, one defect is visible in many pictures, the heatmap flickers (missed pictures, single-picture false alarms), the endpoint can be busy or late, and the belt can stop with a defect in view. Each defect must be counted exactly once per pass.

Input of `DefectTracker.update(regions, t, moving)`: `regions` = full-frame boxes with scores of one analysed picture; `t` = its `captured_at` (monotonic); `moving` = `True`/`False` from the belt state, `None` if unknown (treated as moving). Updates arrive in increasing `t`; pictures can be skipped.

`TrackerConfig` defaults (relative units = fraction of the frame size):

| Field | Default | Setting |
|---|---|---|
| `axis` | `x` | `ANOMALY_BELT_AXIS` |
| `direction` | `-1` (towards smaller coordinates) | `ANOMALY_BELT_DIRECTION` (`-1`, `1`, `0` = unknown) |
| `min_hits` | 3 | `ANOMALY_MIN_HITS` |
| `confirm_window` | 1.5 s | `ANOMALY_CONFIRM_WINDOW` |
| `max_miss` | 1.0 s | `ANOMALY_MAX_MISS` |
| `ghost_ttl` | 3.0 s | `ANOMALY_GHOST_TTL` |
| `merge_gap` | 0.02 | – |
| `gate_along_base`, `gate_along_growth` | 0.06, 0.25 per s | – |
| `gate_back` | 0.02 | – |
| `gate_across` | 0.06 | – |
| `exit_margin` | 0.02 | – |

Algorithm per update:
1. **Merge** regions whose boxes are closer than `merge_gap` on both axes (transitively): union box, max score.
2. **Predict** the centre of every track and ghost along the belt axis: `c + v · (t − last_seen)`; `v` = the track's velocity if it has ≥ 2 matches, else the belt velocity (median of the velocities of tracks matched in the last 2 s, else the last known value); `v = 0` when `moving` is `False`. The across coordinate is not predicted.
3. **Gate**: for each (track or ghost, region) pair, `s = (region_along − predicted_along) · direction` (with `direction = 0`: `s = |region_along − predicted_along|`, symmetric) and `d = |region_across − track_across|`. Admissible if `−gate_back ≤ s ≤ gate_along_base + gate_along_growth · min(Δt, max_miss)` and `d ≤ gate_across`, where `Δt = t − last_seen`. Cost = `|region_along − predicted_along| + d`.
4. **Assign** greedily by increasing cost (live tracks before ghosts at equal cost); each track and region at most once.
5. **Update** matched tracks: box, `last_seen = t`, `hits += 1`, max score; velocity = exponential average (α = 0.5) of `Δalong / Δt` for `Δt ≥ 0.02 s`. A matched ghost becomes a live track again and keeps `counted = True`.
6. **New**: every unmatched region starts a tentative track (`hits = 1`, `first_seen = t`, `counted = False`).
7. **Confirm and count**: a tentative track with `hits ≥ min_hits` and `t − first_seen ≤ confirm_window` becomes counted: `defects += 1`, `last_defect_at`, an event (id, time, max score) is added to `recent` (last 20). A tentative track that does not reach `min_hits` within `confirm_window` is deleted (flicker).
8. **Expire** (only while moving): a counted track unseen for more than `max_miss` becomes a ghost until `t + ghost_ttl`; a tentative track unseen for more than `max_miss` is deleted. Any track or ghost whose predicted centre has passed the exit edge of the ROI (in the belt direction) by `exit_margin` is deleted. Expired ghosts are deleted. While not moving, nothing expires by time.
9. **Snapshot**: an immutable snapshot (`defects`, `since`, `visible` = counted tracks seen in the last 0.5 s, `last_defect_at`, `recent`, current tracks with ids) is published by atomic reference replacement; the web and drawer threads only read snapshots.

`reset()` (web thread, under the tracker lock): `defects = 0`, `since = now`, `recent = []`; tracks and ghosts keep their `counted` flags, so a defect in view is not counted again.

```mermaid
stateDiagram-v2
    [*] --> tentative: unmatched region
    tentative --> counted: hits >= min_hits within confirm_window, defects += 1
    tentative --> [*]: too few hits, or unseen > max_miss, or left the ROI
    counted --> counted: matched
    counted --> ghost: unseen > max_miss while moving
    ghost --> counted: matched again, no new count
    ghost --> [*]: ghost_ttl over, or predicted past the exit edge
    counted --> [*]: predicted past the exit edge
```

Why this design: one-dimensional motion makes a constant-velocity prediction with a direction-aware gate enough (no Kalman filter or appearance model needed); the confirmation window rejects single-picture false alarms; coasting and ghosts bridge missed pictures without double counting; using `captured_at` instead of the answer time makes late and out-of-order answers harmless. Alternative considered: counting when a track crosses a virtual line — rejected because a defect that flickers exactly at the line is counted twice or not at all, and the line must be configured per camera position.

#### 7.4.4 Controller (interlock)
`AnomalyController(tracker, belt)`:
- `decide(result)`: `tracker.update(result.detections, result.captured_at, moving)` with `moving = belt state == "running"` (`None` when the belt is `disabled`, i.e. someone else drives it); `belt.resume()` (no-op unless paused).
- `stop()` (called by the common `ControlLoop` when no result is fresher than `EDGE_CONTROL_MAX_AGE`, when `decide()` fails, and at the end of the pipeline): `belt.pause("no fresh inspection results")` if `BELT_STOP_ON_STALE` (default true), the tracker keeps its state.
- `AnomalyUseCase.close()` (always, also after exceptions and SIGTERM): `belt.close()` → coast + off on all ports, close the HAT.
- For testing the belt without a model: `BELT_STOP_ON_STALE=false` (or `EDGE_DETECTOR=none`, which produces empty but fresh results).

#### 7.4.5 Drawer
`AnomalyDrawer(tracker, overlay, roi)` draws in place, cheap enough for 15–24 fps on the board:
- every region as a red rectangle (BGR `(0, 0, 255)`, thickness like the common `draw`) with `defect NN%` (score as percent);
- `ANOMALY_OVERLAY=heatmap` and a heatmap present: up-scale the low-resolution heatmap to the ROI and tint the pixels with value ≥ `region_low` (0.4) red with alpha 0.4; `none`: no regions, only the counter;
- a thin gray ROI frame if the ROI is not the full frame;
- the counter `Defects: N` in the top-left corner from the latest tracker snapshot.

#### 7.4.6 Fake endpoint (development and tests)
`python -m anomaly_app.fake_endpoint --port 8001 [--delay-ms 40]`: stdlib HTTP server that accepts the contract request, marks pixels with strong red (R > 150, G < 80, B < 80) as anomalous, builds regions with connected components and answers per section 8.1 (score 0.9 for marked regions, 0.1 otherwise; heatmap when requested). It ignores the key. Used by the end-to-end test and `compose.fake.yaml`; never started by `compose.yaml`.

### 7.5 Containers and compose
`use-cases/anomaly/Dockerfile` (build context `use-cases/anomaly`, named context `common`):

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=common requirements.txt /app/requirements-common.txt
COPY requirements.txt /app/requirements-anomaly.txt
RUN pip install --no-cache-dir -r requirements-common.txt -r requirements-anomaly.txt \
 && pip install --no-cache-dir --no-deps buildhat==0.9.0          # only for the HAT firmware files
COPY --from=common edge_video/ /app/edge_video/
COPY --from=common legohat/ /app/legohat/
COPY anomaly_app/ /app/anomaly_app/
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 1000:1000
ENTRYPOINT ["python", "-m", "anomaly_app"]
```

- `use-cases/common/requirements.txt` adds `pyserial==3.5` and `gpiod==2.6.0` (needed by `legohat`); the common Dockerfile also copies `legohat/`.
- `use-cases/anomaly/compose.yaml`: services `mediamtx` (as in common, volume `../common/mediamtx.yml`) and `anomaly` with `build: {context: ., additional_contexts: {common: ../common}}`, `image: edge-anomaly:latest`, `network_mode: host`, the four devices and three groups of 7.3.4 plus the camera/encoder as in common, environment pass-through list (all settings of section 11 by name, `EDGE_ENDPOINT_KEY` and `EDGE_WEB_TOKEN` from the shell only), `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, `mem_limit: 768m`, `init: true`, `stop_grace_period: 10s`, `restart: unless-stopped`, healthcheck `python -c` GET `http://127.0.0.1:${EDGE_WEB_PORT:-8080}/healthz`.
- `use-cases/anomaly/compose.fake.yaml` (override for development and the end-to-end test without hardware): `devices: !reset []`, `group_add: !reset []`, `LEGOHAT_DRIVER=fake`, `EDGE_SOURCE=/media/belt-test.mp4` (volume `./tests/media:/media:ro`), `EDGE_ENCODER=software`, `EDGE_ENDPOINT_URL=http://127.0.0.1:8001/score`, `EDGE_ENDPOINT_KEY=fake`, and a `fake-endpoint` service (same image, `entrypoint: ["python", "-m", "anomaly_app.fake_endpoint", "--port", "8001"]`).
- Run on the board (README step 6), like the common README:

```bash
ENDPOINT="--resource-group arc-on-arm --workspace-name arconarm --name lego-anomaly"
{
  az ml online-endpoint get-credentials $ENDPOINT --query primaryKey -o tsv
  az ml online-endpoint show $ENDPOINT --query scoring_uri -o tsv
} | ssh particle@<board IP> 'read -r EDGE_ENDPOINT_KEY; read -r EDGE_ENDPOINT_URL
  export EDGE_ENDPOINT_KEY EDGE_ENDPOINT_URL
  cd arc-on-arm/use-cases/anomaly && docker compose up -d --build'
```

The common `compose.yaml` and the anomaly `compose.yaml` both use the camera and MediaMTX ports; only one of them may run at a time (README note).

---

## 8. Shared contract between A and B

### 8.1 Endpoint request and response (version 1)
Request (`POST`, `Content-Type: application/json`, `Authorization: Bearer <key>`): the YOLOv5 envelope plus optional options.

```json
{
  "input_data": {"data": ["<base64 JPEG>"]},
  "options": {"threshold_scale": 1.0, "heatmap": false, "heatmap_size": 32}
}
```

- `options` is optional; unknown option keys are ignored. `threshold_scale` 0.25–4.0 (default 1.0): the effective threshold is `low + (threshold − low) · threshold_scale`, so 0.5 stays the decision value. `heatmap` (default false). `heatmap_size` 8–64 (default 32): size of the longer side of the returned heatmap. Values out of range → 400.
- Only the first picture of `data` is analysed.

Response 200: a superset of the YOLOv5 response, so the common YOLO parser still reads the boxes.

```json
[
  {
    "boxes": [
      {"box": {"topX": 0.412, "topY": 0.205, "bottomX": 0.518, "bottomY": 0.611}, "label": "defect", "score": 0.83}
    ],
    "anomaly": {
      "version": 1,
      "score": 0.83,
      "anomalous": true,
      "threshold_scale": 1.0,
      "map_size": [256, 256],
      "heatmap": {"width": 32, "height": 32, "encoding": "u8-base64", "data": "<base64 of width*height bytes>"},
      "model": {"name": "lego-anomaly-qnn", "version": "1"},
      "timing_ms": {"preprocess": 4.1, "inference": 9.7, "postprocess": 0.9}
    }
  }
]
```

- `boxes`: regions sorted by score, at most `max_regions`; coordinates relative to the **sent picture** (0..1, clipped; letterbox padding removed if used); `score` = max normalised value in the region (0.5–1.0); `label` always `defect`.
- `anomaly.score` = max of the normalised map (0..1), `anomalous` = `score ≥ 0.5`. `heatmap` is present only if requested: row-major `uint8` (0..255 = normalised 0..1), aspect ratio of the model output. `model.name`/`version` come from `AZUREML_MODEL_DIR` (`…/models/<name>/<version>/…`) if available, else `null`.
- Errors: 400 `{"error": "<reason>"}` for invalid JSON, base64, JPEG, size or options; 405 for other methods; 500 `{"error": "internal"}` without details. The edge treats every non-200 answer as `DetectorUnavailable` (existing behaviour).

JSON Schema of the response (normative; both packages validate their examples and test outputs against it):

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "array", "minItems": 1, "maxItems": 1,
  "items": {
    "type": "object", "required": ["boxes", "anomaly"],
    "properties": {
      "boxes": {"type": "array", "items": {
        "type": "object", "required": ["box", "label", "score"],
        "properties": {
          "box": {"type": "object", "required": ["topX", "topY", "bottomX", "bottomY"],
                  "properties": {"topX": {"type": "number", "minimum": 0, "maximum": 1},
                                 "topY": {"type": "number", "minimum": 0, "maximum": 1},
                                 "bottomX": {"type": "number", "minimum": 0, "maximum": 1},
                                 "bottomY": {"type": "number", "minimum": 0, "maximum": 1}}},
          "label": {"const": "defect"},
          "score": {"type": "number", "minimum": 0, "maximum": 1}}}},
      "anomaly": {"type": "object", "required": ["version", "score", "anomalous", "threshold_scale", "map_size"],
        "properties": {
          "version": {"const": 1},
          "score": {"type": "number", "minimum": 0, "maximum": 1},
          "anomalous": {"type": "boolean"},
          "threshold_scale": {"type": "number"},
          "map_size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
          "heatmap": {"type": "object", "required": ["width", "height", "encoding", "data"],
                      "properties": {"width": {"type": "integer"}, "height": {"type": "integer"},
                                     "encoding": {"const": "u8-base64"}, "data": {"type": "string"}}},
          "model": {"type": "object"},
          "timing_ms": {"type": "object"}}}}}
}
```

### 8.2 `settings.json`
Written by the training runbook, extended by the converter, read by the scoring script. Example (invented values):

```json
{
  "schema": 1,
  "task": "anomaly",
  "model_file": "model.onnx",
  "input": {"name": "input", "shape": [1, 3, 256, 256], "layout": "NCHW", "color": "RGB",
            "resize": "stretch", "interpolation": "area", "pad_value": 114, "scale": "unit",
            "mean": null, "std": null},
  "output": {"name": "anomaly_map", "shape": [1, 1, 256, 256]},
  "anomaly": {"low": 0.0031, "threshold": 0.4127, "blur_sigma": 2.0, "region_low": 0.4,
              "min_region_area": 0.0004, "max_regions": 10},
  "training": {"model": "EfficientAd", "model_args": {"model_size": "small"}, "anomalib": "2.9.1",
               "job": "lego-anomaly-train-example", "images": {"train": 71, "val": 15, "test": 15},
               "threshold_quantile": 1.0, "threshold_margin": 0.25},
  "qnn": {"model_file": "model.qdq.onnx", "source_model_file": "model.onnx", "activation": "uint16",
          "weight": "uint8", "per_channel": false, "cut": "none", "outputs": ["anomaly_map"],
          "calibration": {"pictures": 101, "samples": 131, "perturbed": 30},
          "metrics": {"anomaly_map_pearson_mean": 0.994, "decision_agreement": 1.0},
          "onnxruntime": "1.24.2"}
}
```

Rules: the training runbook owns `schema`, `task`, `model_file`, `input`, `output`, `anomaly`, `training`; the converter owns only `qnn` and never changes other keys (for YOLOv5 settings from AutoML it adds `qnn` and records its effective preprocessing as `qnn.input`); the scoring script reads `input`, `anomaly` and `qnn.model_file`. `min_region_area` is a fraction of the map area.

### 8.3 Post-processing (identical in training evaluation, converter comparison and scoring)
1. `M` = model output `[1, 1, h, w]` as `float32` `h×w`; if `blur_sigma > 0`: `cv2.GaussianBlur(M, (0, 0), blur_sigma)`.
2. `t = low + (threshold − low) · threshold_scale`; `N = clip(0.5 · (M − low) / (t − low), 0, 1)`.
3. Picture score = `max(N)`; anomalous = score ≥ 0.5.
4. Regions (hysteresis): connected components (8-connectivity, `cv2.connectedComponentsWithStats`) of `N ≥ region_low`; keep components that contain at least one pixel ≥ 0.5 and whose area ≥ `min_region_area · h · w`; box = component bounding box divided by `(w, h)` (and mapped back through the letterbox if used); score = max of `N` in the component; sort by score, keep `max_regions`.
5. Heatmap (if requested): `cv2.resize(N, size, interpolation=INTER_AREA)`, `round(N · 255)` as `uint8`, base64.

---

## 9. Errors and edge cases

| Situation | Expected behaviour |
|---|---|
| Endpoint unreachable, 403, 429, 5xx, timeout | Common behaviour: the video continues with the last regions (≤ 0.5 s old) or none; statistics count `failed`/`busy`; after `EDGE_CONTROL_MAX_AGE` the belt pauses (if `BELT_STOP_ON_STALE`); the web status shows `endpoint_error`; the tracker keeps its tracks |
| Malformed endpoint response | `DetectorUnavailable("unexpected answer …")`, as above; the key never appears in logs |
| Camera missing at start | Exit with error (common behaviour), compose restarts the container |
| HAT serial device missing or no answer | Belt `fault` with reason; video, inspection and counting continue; `POST /api/belt/start` → 503 with the reason |
| HAT firmware upload fails | `fault`; next start request tries once more |
| Serial write error while running | `fault`, one `coast` attempt on both ports, logged once |
| No motor on port A or B | `fault` (`no motor on port A`) |
| `BELT_ENABLED=false` or `LEGOHAT_DRIVER=none` | Belt `disabled`; start/stop → 503; panel shows "disabled" |
| SIGTERM / SIGINT / `docker compose stop` | Pipeline stops, `ControlLoop` calls `stop()` (pause), `UseCase.close()` sends coast + off, exit 0 within `stop_grace_period` |
| Exception in the pipeline or controller | `close()` still runs (finally); exit non-zero; compose restarts |
| Container killed (SIGKILL, OOM) or board power loss | Motors keep their last command (residual risk, section 10) |
| Belt stopped with a defect in view | Tracks do not expire; no recount when the belt restarts |
| Defect flickers, endpoint skips pictures | Coasting up to `max_miss`, then ghost up to `ghost_ttl`: no recount |
| Same product again after a full lap | Counted again (Q1) |
| Region outside the ROI or NaN coordinates | Clipped to 0..1 / ignored |
| Reset while a defect is in view | Counter 0; the visible defect is not counted again |
| Web: wrong content type / foreign origin / missing token / body > 4 KB / unknown path / wrong method | 415 / 403 / 401 / 413 / 404 / 405, JSON `{"error": …}`, no action executed |
| Start with speed outside ±`BELT_MAX_SPEED` | 400 |
| Invalid setting at start (e.g. `ANOMALY_ROI=0,0,2,1`) | Parser error, exit 2 (common behaviour) |
| Training: < 10 pictures, unknown model, bad model arguments | Exit 2 with a clear message |
| Training: export has a dynamic dimension or > 1 output | Exit 3 |
| Training: EfficientAD downloads fail (Imagenette, weights) | Job fails with the download error; README mentions `--imagenet-dir` with a data asset as a workaround |
| Converter: no pictures, unknown output name, heads not found | Exit 2 / 2 / 3 with the available names |
| Converter: settings `input` contradicts an explicit option | Exit 2 unless `--force-input` |
| Quantized model has an op the HTP does not support | Scoring `init()` fails (no CPU fallback by design); the deployment fails and shows the ORT error in the logs |
| Deployment rolling update with 4/4 NPU slots | `OutOfQuota`: follow 6.6.3 |
| `settings.json` not found in the model folder | Scoring `init()` raises `RuntimeError` naming the searched folders |

## 10. Security

Trust boundaries: (1) the LAN ↔ the web server of the app (can move motors and reset the counter); (2) the LAN ↔ MediaMTX (video, read-only, unchanged); (3) the app ↔ the endpoint (key auth over HTTP on localhost/LAN); (4) Azure ML jobs ↔ the internet (pip, Docker Hub, Imagenette, GitHub weights); (5) the container ↔ the host devices.

- **Web server exposure:** `EDGE_WEB_HOST` (default `0.0.0.0`, can be set to one interface or `127.0.0.1`), `EDGE_WEB_PORT` (0 = off in common; 8080 in the anomaly compose). HTTP only; the README says it belongs on a trusted LAN.
- **State-changing requests** (all `POST`):
  - `Content-Type: application/json` required (415 otherwise): a cross-site HTML form cannot send it, and a cross-origin `fetch` with it needs a CORS preflight, which the server never approves (no CORS headers at all).
  - `Origin`, if present, must equal `http://<Host header>` or be listed in `EDGE_WEB_ALLOWED_ORIGINS` (403 otherwise); if `Origin` is absent but `Sec-Fetch-Site` is present, it must be `same-origin` or `none`.
  - Optional token: if `EDGE_WEB_TOKEN` is set, `Authorization: Bearer <token>` is required, compared with `hmac.compare_digest` (401 otherwise). The token comes only from the environment (shell, like the endpoint key), is never logged and never written to the page.
  - Body ≤ 4096 bytes (413), JSON object only (400).
- **Response headers:** `X-Frame-Options: DENY` (no clickjacking of the motor buttons), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` on the API. The page script writes status values with `textContent` only; extension panels are static HTML without inline scripts.
- **Endpoint key:** unchanged handling: `EDGE_ENDPOINT_KEY` from the shell through compose, not a command-line option, never in files, logs or error messages (existing test). `smoke_test.py` reads it from the environment too.
- **Scoring script input validation:** body ≤ 4 MB, picture ≤ 4096×4096, options validated, errors without echo of the input.
- **Container:** non-root (uid 1000), `cap_drop: [ALL]`, `no-new-privileges`, no privileged mode, only the needed devices (camera, encoder, `/dev/ttyHS2`, `/dev/gpiochip4`) with numeric groups. Note for the reviewer: the gpiochip device gives access to all 176 TLMM lines, not only line 61 (the kernel offers no per-line device); the app requests only the configured lines.
- **Azure:** no new role assignments, no ACR, jobs use the workspace's default identity; the data asset contains only renders. Jobs install pinned packages from PyPI and pull public images (supply-chain risk accepted for a demo; versions pinned). anomalib verifies the hash of its downloads **[verify]**.
- **Residual risks (accepted for the demo, documented in the README):** motors keep running if the app is killed with SIGKILL, by the OOM killer or if the board loses power, because the Build HAT has no host watchdog; mitigations: `init: true`, `stop_grace_period`, motors stopped at every start, physical access to the HAT power switch. The web page has no TLS, so the token can be sniffed on the LAN. The endpoint uses HTTP (as today).

## 11. Configuration reference

Edge app (all also as command-line options; `EDGE_*` from common, the rest added by the use case/legohat):

| Variable | Default (anomaly) | Meaning |
|---|---|---|
| `EDGE_ENDPOINT_URL` | `http://127.0.0.1/api/v1/endpoint/lego-anomaly/score` | scoring URI |
| `EDGE_ENDPOINT_KEY` | – (required with the endpoint detector) | endpoint key, environment only |
| `EDGE_ENDPOINT_SIZE` | 512 | longer side of the sent ROI crop |
| `EDGE_FPS` | 15 | frame rate |
| `EDGE_WORKERS` | 4 | parallel requests = endpoint instances |
| `EDGE_CONTROL_MAX_AGE` | 2.0 | seconds without a fresh result before the belt pauses |
| `EDGE_CONFIDENCE` | 0 | drop regions below this score |
| `EDGE_IOU` | 0 | common NMS off |
| `EDGE_WEB_HOST` | `0.0.0.0` | bind address |
| `EDGE_WEB_PORT` | 8080 (common: 0 = off) | web port |
| `EDGE_WEB_VIDEO_URL` | `http://{host}:8889/video` | iframe source |
| `EDGE_WEB_ALLOWED_ORIGINS` | – | extra allowed origins, comma-separated |
| `EDGE_WEB_TOKEN` | – (off) | bearer token for POST, environment only |
| `ANOMALY_ROI` | `0,0,1,1` | analysed area `x,y,w,h` (relative) |
| `ANOMALY_OVERLAY` | `boxes` | `boxes`, `heatmap` or `none` |
| `ANOMALY_HEATMAP_SIZE` | 32 | requested heatmap size (8–64) |
| `ANOMALY_THRESHOLD_SCALE` | 1.0 | sent as `options.threshold_scale` (0.25–4) |
| `ANOMALY_BELT_AXIS` | `x` | `x` or `y` |
| `ANOMALY_BELT_DIRECTION` | `-1` | `-1`, `1` or `0` (unknown) |
| `ANOMALY_MIN_HITS` | 3 | pictures needed to count a defect |
| `ANOMALY_CONFIRM_WINDOW` | 1.5 | seconds to collect them |
| `ANOMALY_MAX_MISS` | 1.0 | seconds a track survives without a match |
| `ANOMALY_GHOST_TTL` | 3.0 | seconds a counted track suppresses recounting |
| `BELT_ENABLED` | `true` | belt control on/off |
| `BELT_SPEED` | 30 | −100..100, sign = direction |
| `BELT_MAX_SPEED` | 100 | limit for the speed in a start request |
| `BELT_MODE` | `speed` | `speed` (PID, encoder motors) or `pwm` |
| `BELT_MOTOR_A`, `BELT_MOTOR_B` | `A`, `B` | HAT ports |
| `BELT_B_REVERSED` | `true` | motor B runs with the opposite sign |
| `BELT_STOP_ON_STALE` | `true` | pause the belt without fresh inspection results |
| `LEGOHAT_DRIVER` | `buildhat` | `buildhat`, `fake` or `none` |
| `LEGOHAT_SERIAL` | `/dev/legohat-serial` | serial device in the container |
| `LEGOHAT_GPIO_CHIP` | `/dev/legohat-gpiochip` | GPIO chip in the container |
| `LEGOHAT_RESET_LINE` | 61 | reset line (header pin 7) |
| `LEGOHAT_BOOT0_LINE` | – (not wired) | 158 if header pin 15 is wired |
| `LEGOHAT_PLIMIT` | 0.7 | motor power limit (0–1) |
| `LEGOHAT_FIRMWARE_DIR` | – (from the `buildhat` distribution) | folder with `firmware.bin`, `signature.bin`, `version` |

Compose host variables: `CAMERA` (`/dev/video2`), `ENCODER` (`/dev/video1`), `HAT_SERIAL` (`/dev/ttyHS2`), `HAT_GPIOCHIP` (`/dev/gpiochip4`), `VIDEO_GID` (44), `DIALOUT_GID` (20), `GPIO_GID` (1000).

Azure ML names: data asset `lego-anomaly-good`; models `lego-anomaly-onnx` (float) and `lego-anomaly-qnn` (quantized); experiments `lego-anomaly-train`, `lego-anomaly-quantize`, `qnn-convert`; endpoint `lego-anomaly`, deployment `qnn`.

## 12. Acceptance criteria

All criteria are testable without the physical belt, camera, HAT or board unless marked **(board)**; those are manual checks after the assembly and the user's approval.

Common (`edge_video`, package B)
1. Given the current `use-cases/common/tests/test_edge_video.py` unchanged, when `python -m pytest` runs in `use-cases/common`, then all its tests pass.
2. Given `EDGE_WEB_PORT` unset, when `python -m edge_video --source test --detector none --encoder software` runs, then the process has no listening TCP socket.
3. Given `extra` that adds `belt-speed` with `env="BELT_SPEED"`, when `BELT_SPEED=40`, then `args.belt_speed == 40`; `BELT_SPEED=fast` exits with code 2; `--belt-speed 10` wins over the variable; `defaults={"fps": 15}` changes the default but `EDGE_FPS=24` still wins.
4. Given an `EndpointDetector` with a custom adapter, when `detect()` runs against a stub server, then the server receives the adapter's body with the bearer key and `detect()` returns the adapter's result; without an adapter the YOLOv5 tests still pass.
5. Given `Pipeline(drawer=f)`, when 30 pictures stream, then `f` is called once per streamed picture in capture order; without `drawer`, monkeypatching `edge_video.pipeline.draw` still takes effect.
6. Given a running `WebServer` with two extensions, when `GET /api/status`, then the JSON contains `pipeline` (all keys of 7.1.3) and each extension's status under its name; `GET /` contains both panels and the iframe; `GET /healthz` returns 200 `ok`.
7. Given a POST to an extension action: with `Content-Type: text/plain` → 415; with `Origin: http://evil.example` → 403; with `EDGE_WEB_TOKEN` set and no or a wrong bearer → 401, correct → 200; body of 5000 bytes → 413; unknown action → 404; `GET` on an action → 405; in every rejected case the action is not called. Every API response has `X-Frame-Options: DENY` and `Cache-Control: no-store`.
8. Given `EDGE_WEB_HOST=127.0.0.1`, when the server starts, then it accepts connections on 127.0.0.1 and refuses them on another local address.

LEGO HAT (`legohat`, package B)
9. The checksum function returns 1 for `b""`, 568 for `b"belt"` and 3426738657 for `bytes(range(256))`.
10. Given a fake serial port that answers like the bootloader, when `BuildHat.open()` runs, then the written byte sequence is exactly `clear`, `load <len> <checksum>`, STX + firmware + ETX, `signature <len>`, STX + signature + ETX, `reboot` (with `\r`), and `open()` returns after `Done initialising ports`; with a matching firmware version no upload happens; with no answer a reset pulse is made on the fake GPIO line 61 and detection is retried; still no answer → `HatError("HAT not found")`.
11. Given an opened `BuildHat` on a fake serial port, `run_speed("A", 30)` writes the one-time set-up commands and then the speed-mode command of 7.3.2 for port 0, a second call with 40 writes only `port 0 ; set 40`, `coast("B")` writes `port 1 ; coast`, and the port was opened with 115200 baud and `rtscts=False`.
12. Given a `Belt` with a `FakeHat`, `BELT_SPEED=30`: `start()` → motor A +30 and motor B −30; `BELT_SPEED=-30` → A −30, B +30; `b_reversed=False` → both +30; `stop()` → coast on both; `close()` → coast + off on all ports, twice without error.
13. Given a running belt, when `pause()`, then both motors coast, `state == "paused"`, `desired == "running"`; `resume()` → running; after `stop()`, `resume()` does nothing.
14. Given a `FakeHat` whose next write raises, when `start()`, then `state == "fault"` with the reason, no exception leaves `Belt`, and `POST /api/belt/start` returns 503.
15. Given `buildhat==0.9.0` installed with `--no-deps`, when the default firmware folder is resolved, then the three files are found and `gpiozero` was not imported.

Anomaly app (package B)
16. Given a 1280×720 frame, `ANOMALY_ROI=0.25,0.1,0.5,0.8` and `EDGE_ENDPOINT_SIZE=512`, when `build_request()` runs, then the JPEG is 512×461 (±1) of the ROI content (the 640×576 crop scaled by 0.8) and `options.threshold_scale` is present; `heatmap` options are sent only with `ANOMALY_OVERLAY=heatmap`; a response box `(0, 0, 1, 1)` is parsed to `(0.25, 0.1, 0.75, 0.9)`.
17. Given a response that is valid against the schema of 8.1, `parse_response()` returns `Detections` with `extra.score`, `extra.anomalous` and a decoded `uint8` heatmap of the given size; a YOLO-style response without `anomaly` gives regions with an empty `extra`; a malformed response makes `detect()` raise `DetectorUnavailable`.
18. Given one region moving 0.01 of the width per picture at 15 fps right to left across the full ROI with 30 % of the pictures missing (seeded), when fed to the tracker, then `defects == 1`.
19. Given 300 pictures with a single-picture region at a random place in every 10th picture (never at the same place twice in a row), then `defects == 0`.
20. Given two regions 0.25 apart along the belt moving together with 20 % independent misses, then `defects == 2`.
21. Given `moving=False` and one stationary region visible in random 40 % of the pictures for 30 s with gaps up to 5 s, then `defects == 1`; when `moving` becomes `True` and the region moves out of the ROI, still 1.
22. Given a moving defect that disappears for 2 s (longer than `max_miss`, shorter than `ghost_ttl`) and reappears at its predicted position, then `defects == 1`; given it leaves past the exit edge and a defect later enters again from the entry edge, then `defects == 2`.
23. Given a counted defect in view, when `reset()`, then `defects == 0` while the defect stays visible; a new defect afterwards gives `defects == 1`.
24. Given `direction=-1`, a region that jumps 0.05 against the belt direction starts a new track; with `direction=0` it is matched to the existing track.
25. Given the belt desired `running` with a `FakeHat`, when no result arrives for `EDGE_CONTROL_MAX_AGE`, then both motors coast and the status is `paused`; when results arrive again, the motors run with the same speeds; with `BELT_STOP_ON_STALE=false` the motors never coast because of missing results.
26. Given the app running as a process with `LEGOHAT_DRIVER=fake`, a file source and the fake endpoint, when it receives SIGTERM, then the fake HAT log ends with coast + off for all ports and the exit code is 0.
27. Given a frame and one region, the drawer makes the pixels on the box edge BGR `(0, 0, 255)` and writes the counter; `ANOMALY_OVERLAY=heatmap` with a heatmap tints the hot area red; `ANOMALY_OVERLAY=none` changes only the counter area.
28. Given the app in a browser (Playwright) with the fake HAT and the fake endpoint, the page shows the counter, Reset sets it to 0, Start shows `running` and the fake HAT received A +30 / B −30, Stop shows `stopped`, the iframe source is `http://<host>:8889/video`, and the browser console has no errors.
29. Given `compose.yaml` + `compose.fake.yaml` in the sandbox Docker engine and the synthetic test video (`tests/make_test_video.py`: products moving right to left, N of them marked with a red patch per loop), when the stack has run for one full loop of the video plus 5 s, then `GET /api/status` reports `defects == N`, and no traceback appears in the logs.
30. The anomaly image builds for `linux/arm64` (and `linux/amd64` for the sandbox), runs as uid 1000, `docker compose config` succeeds for both compose files, and the anomaly service has exactly the devices and groups of 7.3.4.

Azure ML side (package A)
31. Given `use-cases/anomaly/azureml/data/lego-anomaly-good.yaml`, `az ml data create -f` creates `lego-anomaly-good` version 1 (package A may run it), and `az ml data show` plus a listing of the uploaded folder shows 101 files.
32. Given the Training_pics folder, when `python train.py --data use-cases/anomaly/data/Training_pics --model Stfpm --model-args "backbone=resnet18" --image-size 64,64 --max-steps 5 --synthetic-defects 4 --accelerator cpu --output /tmp/out` runs locally, then it exits 0 and writes `model.onnx` (input `[1, 3, 64, 64]`, single output `[1, 1, 64, 64]`, no `dim_param`), `settings.json` valid per 8.2 and `metrics.json` with every metric of 6.2.5 that applies (no `real_*`). The same with `--model EfficientAd --imagenet-dir <tiny fake ImageFolder>` passes (marked slow).
33. `--model Nope` and `--model-args "x=="` exit with code 2 and a message; a data folder with 5 pictures exits with code 2.
34. Given raw validation scores `[0.20, 0.25, 0.30]`, `low = 0.05`, `Q = 1.0`, `M = 0.25`, then `threshold == 0.05 + (0.30 − 0.05) · 1.25 = 0.3625`, and a raw map value 0.3625 normalises to 0.5.
35. `synth_defects.py` with the same seed returns identical pictures and masks; every mask is non-empty; pixels outside the mask are unchanged.
36. Given a tiny conv model with one output and settings with an `input` section, when `convert_qnn.py --preset anomaly` runs, then `model.qdq.onnx` contains `QuantizeLinear`/`DequantizeLinear` nodes, has the static input shape, `settings.json` keeps every original key unchanged and has a `qnn` section, and `quantization.json` contains `pearson`, `mse`, `max_abs_err`, `rel_l2`, `saturated_fraction` aggregates and `decision_agreement`.
37. Given a small YOLO-like model with three 5-D outputs, the `yolov5` preset keeps exactly those three outputs; `python azureml/model-register/convert-qnn.py --model X/model.onnx --images DIR` writes `X/model.qdq.onnx`. Optional manual regression (private float model, not committed): the op-type histogram of the new output equals that of the old script's output.
38. `--cut outputs --outputs missing` exits 2 and lists the available outputs; an explicit `--input-size` that contradicts the settings `input` exits 2 without `--force-input`.
39. For the same settings and picture, the converter's preprocessing and the scoring script's preprocessing produce identical arrays.
40. Given the scoring functions with a CPU stand-in model whose map has one hot blob, the response validates against the schema of 8.1, has one region whose box covers the blob within one map pixel, and `anomaly.score` follows 8.3; `threshold_scale=2` gives no region and `anomalous == false`; `heatmap=true, heatmap_size=16` returns 16×16 bytes; invalid base64, a non-JPEG and `heatmap_size=100` return 400 with a JSON error; GET returns 200.
41. `find_model_dir()` finds `settings.json` in the root folder and in a single subfolder, and raises `RuntimeError` when none or two subfolders have it.
42. The deployment YAML has `endpoint_name: lego-anomaly`, `instance_type: gpuinstancetype`, `min_instances == max_instances == 4`, `code: ../scoring`, and the `scoring/` folder contains only runtime files; the endpoint YAML has `compute: azureml:tachyon-compute` and `auth_mode: key`.
43. The training job YAML has no `compute` key, `instance_type: Standard_NC4as_T4_v3`, `limits.timeout ≤ 10800`, and an `environment` with only `image`; the quantization job YAMLs have no `compute` key, `Standard_E4s_v3`, and only `image`.
44. `smoke_test.py` against the fake endpoint prints a score per picture and the averages; with `--expect-normal` it exits 1 if any answer is anomalous and 0 otherwise; it fails with a clear message if `EDGE_ENDPOINT_KEY` is missing.
45. `use-cases/anomaly/README.md` contains steps 1–6 with the commands of this spec, the model table, the measurement table, the directory answer and the retraining section; `azureml/azureml-readme.md` points to `azureml/model-convert/`.

Board checks after approval **(board)**
46. After 6.6.2, `smoke_test.py --expect-normal` on 20 training pictures exits 0 and reports `inference` < 30 ms on average.
47. With the assembled belt, a deliberately broken product passing three times gives a counter of 3 (one per lap, Q1), Start/Stop moves/stops the belt, and `docker compose stop` stops the motors.

## 13. Test approach

| Area | Tests | Data | Needs |
|---|---|---|---|
| `edge_video` (1–8) | pytest unit/integration with stub HTTP servers and fake source/publisher (existing style) | generated arrays | Python, numpy, OpenCV |
| `legohat` (9–15) | pytest with a scripted fake serial object (bytes in/out) and a fake GPIO line; no real devices | invented firmware bytes (e.g. 1 KB of a fixed pattern) | pyserial (import only), gpiod (import only, monkeypatched) |
| Tracker (18–24) | pure pytest, seeded synthetic region sequences generated in the test | invented | – |
| Adapter, drawer, controller (16, 17, 25, 27) | pytest; contract examples from section 8.1 copied into the tests and validated with `jsonschema` | invented | jsonschema (test only) |
| Process and browser (26, 28) | subprocess run with signals; Playwright via the `playwright` MCP server or Playwright tests | synthetic video | FFmpeg; a browser |
| End-to-end (29, 30) | `docker compose -f compose.yaml -f compose.fake.yaml up` in the sandbox Docker engine, poll `/api/status` | `tests/make_test_video.py` output (generated, not committed) | Docker engine (DinD), buildx for arm64 |
| Training (32–35) | pytest for parsing/split/threshold/synthetic defects; local CPU smoke run of `train.py` with STFPM (slow marker) | `use-cases/anomaly/data/Training_pics` | anomalib + torch CPU (large install; run in a disposable container) |
| Converter (36–39) | pytest with tiny models built with `onnx.helper`; ORT CPU | random/synthetic pictures | onnx, onnxruntime, OpenCV |
| Scoring (40, 41) | pytest of the pure functions with a CPU `InferenceSession` stand-in; `azureml.contrib.services` modules stubbed in `sys.modules` | tiny ONNX model | onnxruntime, OpenCV, jsonschema |
| YAML and docs (42, 43, 45) | pytest that loads the YAML files and checks the keys; doc checks by review | – | PyYAML |
| Board (46, 47) | manual, after approval | training pictures, real belt | board, Azure |

Commands: `cd use-cases/common && python -m pytest`; `cd use-cases/anomaly && python -m pytest tests` (a `tests/conftest.py` adds `../common` to `sys.path`); `cd use-cases/anomaly && python -m pytest azureml/tests`; `cd azureml/model-convert && python -m pytest`. Ruff is not configured in the repo; follow the existing style (no new linter config).

## 14. Work packages

The two packages run in parallel in separate worktrees based on `usecase/anomaly` after this commit. They share no code; they share only the contract of section 8 (both copy the JSON Schema and examples into their tests). The only shared file is `use-cases/anomaly/README.md`, whose skeleton (headings with `[A]`/`[B]` owner markers) is committed with this spec; each package edits only its own sections.

### Package A: Azure ML side
Owns (creates or changes):
- `azureml/model-convert/**` (new): `convert_qnn.py`, `preprocess.py`, `perturb.py`, `presets/yolov5.json`, `presets/anomaly.json`, `requirements.txt`, `job.yaml`, `tests/**`
- `azureml/model-register/convert-qnn.py` (wrapper)
- `azureml/azureml-readme.md` (converter section)
- `use-cases/anomaly/azureml/**` (new): `data/lego-anomaly-good.yaml`, `train/{job.yaml,train.py,synth_defects.py,requirements.txt}`, `quantize/job.yaml`, `scoring/score_anomaly_qnn.py`, `deployment/{endpoint.yaml,deployment.yaml}`, `smoke_test.py`, `tests/**`
- `use-cases/anomaly/README.md`: sections marked `[A]` (introduction, How it works, Model choice, steps 1–5, retraining, Azure troubleshooting)
- Root `README.md`: the Anomaly row of the use-case table (status)
Allowed Azure actions: create the data asset and upload the pictures (6.1.2). Not allowed before the user's approval: training job, quantization job, endpoint deletion/creation, deployment.

### Package B: edge side
Owns (creates or changes):
- `use-cases/common/edge_video/{config.py,detector.py,pipeline.py}` (additive changes), `use-cases/common/edge_video/{web.py,app.py}` (new)
- `use-cases/common/legohat/**` (new)
- `use-cases/common/tests/test_web.py`, `use-cases/common/tests/test_legohat.py` (new); `test_edge_video.py` only gets new test functions appended
- `use-cases/common/{requirements.txt,Dockerfile,.dockerignore,README.md}`
- `use-cases/anomaly/anomaly_app/**`, `use-cases/anomaly/tests/**`, `use-cases/anomaly/{Dockerfile,.dockerignore,compose.yaml,compose.fake.yaml,requirements.txt}` (new)
- `use-cases/anomaly/README.md`: sections marked `[B]` (Directory structure, step 6, edge troubleshooting)
No Azure actions; no changes on the board (read-only checks allowed).

Shared contract: section 8.1 (request/response v1 and its JSON Schema) and section 8.2/8.3 (`settings.json` semantics, normalised score with 0.5 as threshold). A change to the contract needs an update of this spec first.

## 15. README outline (`use-cases/anomaly/README.md`)
1. Title and introduction: purpose, status (belt not assembled, Azure steps after approval) **[A]**
2. How it works: the overview diagram of section 4 **[A]**
3. Model choice: table of 6.2.8, sim-to-real note, measurement table to fill **[A]**
4. Directory structure: tree and the shared vs use-case answer of section 5 **[B]**
5. Step 1 Export the training pictures from Blender (6.1.1) **[A]**
6. Step 2 Create the data asset (6.1.2) **[A]**
7. Step 3 Train the model: command, switching models, metrics, cost, register (6.2) **[A]**
8. Step 4 Convert the model for the NPU: serverless job, options, comparison metrics, register, local use (6.3) **[A]**
9. Step 5 Deploy the endpoint: delete `yolov5-qnn`, create, smoke test, update procedure and pitfalls (6.6) **[A]**
10. Step 6 Run the processing program: wiring table (3.3), container access, run on the board, run without hardware (`compose.fake.yaml`), web page and API, settings (section 11), tracking parameters, tests **[B]**
11. Retrain with real camera pictures (6.2.9) **[A]**
12. Troubleshooting: Azure ML/endpoint **[A]**; edge app and LEGO HAT **[B]**

## 16. Open questions (each with the default the implementers use until the user decides)

- Q1 **Laps:** the belt is a loop, so a defective product passes the camera again after each lap. Count it again on every pass (default), or try to recognise it (would need the loop period or product identities)?
- Q2 **Training pictures:** the 101 renders cover only ≈30 px of belt movement (≈7 % of the ≈440 px product pattern). Re-render about 200 frames spread over at least one full pattern period (and optionally lighting/camera variations) before the first training run? Default: yes, the user renders on Windows (Blender is not available in the sandbox); if not, training starts with the existing 101 pictures and the README documents the risk.
- Q3 **BOOT0:** `pinout.txt` wires only RESET, TX, RX and GND; the `buildhat` library also drives BOOT0 (Pi GPIO22, header pin 15 = Tachyon `GPIO_158`) low during a reset. Default: not wired (`LEGOHAT_BOOT0_LINE` empty); wire pin 15 and set 158 if the HAT does not answer after a reset.
- Q4 **Motors A/B:** which motor type, and speed-controlled (needs encoders) or plain PWM? Default: speed-controlled, `BELT_SPEED=30`.
- Q5 **No inspection results:** pause the belt and resume automatically when results come back (default), or stop and wait for a manual start?
- Q6 **Web token:** require `EDGE_WEB_TOKEN` by default? Default: off (LAN demo); the JSON/Origin checks are always on.
- Q7 **Command syntax in the README:** bash (default, as `use-cases/common/README.md`) or PowerShell (as `azureml/azureml-readme.md`)?
- Q8 **Training cost:** serverless `Standard_NC4as_T4_v3`, `max_steps=70000` (anomalib reference), estimated ≈ 1 USD and at most ≈ 2.2 USD per EfficientAD run. Accept, or start with fewer steps (e.g. 20 000) for a cheaper first run? Default: 70 000 with the 150-minute cap.
- Q9 **Frame rate:** 15 fps for the anomaly app (default: less CPU and heat, 100 % own answers) or 24 fps like the common pipeline?
