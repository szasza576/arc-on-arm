# Anomaly detection on the LEGO conveyor belt

<!--
Skeleton committed with SPEC.md. Two work packages fill it in parallel, each only in its own sections,
so that the branches merge without conflicts. Do not move or rename the headings.
  [A] = work package A (Azure ML side), [B] = work package B (edge side). See SPEC.md, section 15.
-->

A LEGO conveyor belt carries LEGO "products" past the USB camera of the Particle Tachyon. The model is trained **only on pictures of good products** and returns a heatmap of the deviation from them, so any defect (missing brick, wrong colour, wrong length, shifted brick) is found without labels. The board draws the defects in red on the live video, counts them on a web page and starts/stops the belt.

Status: the training pictures are rendered from the digital twin in Blender; the physical belt is not assembled yet. After the assembly the model is retrained on camera pictures ([Retrain with real camera pictures](#retrain-with-real-camera-pictures)). The design is in [SPEC.md](SPEC.md).

## How it works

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

- **Runbook 1 (training)** trains an [anomalib](https://github.com/open-edge-platform/anomalib) model on the good pictures (the model is a job input, EfficientAD-S first) and exports only its raw anomaly map as a static-shape ONNX. It also computes the threshold from held-out good pictures and writes it to `settings.json`.
- **Runbook 2 (quantization)** is the generic converter [azureml/model-convert](../../azureml/model-convert): it makes a QDQ model for the NPU with calibration pictures and compares it with the float model.
- **The endpoint** runs the quantized model on the NPU and answers in the YOLOv5 format (one `defect` box per region above the threshold), so the shared edge client reads it unchanged.
- **The edge app** counts the defects, draws them in red and drives the belt through the LEGO Build HAT (step 6).

## Model choice

The training runbook takes any anomalib model class as a job input, so the options below can be trained and measured with the same metrics.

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

Measurements (fill in one row per run; the metrics are in MLflow and in `metrics.json` / `settings.json` of the models):

| Model | Run | `synthetic_auroc` | `good_test_max` | `train_seconds` | `pearson_min` (quantized) | NPU inference ms |
|---|---|---|---|---|---|---|
| EfficientAD-S | trial, 3000 steps | | | | | |

`good_test_max` (highest normalised score of held-out good pictures) must stay below 0.5. `synthetic_auroc` and `synthetic_recall` use seeded synthetic defects (recoloured, erased, shifted rectangles) and are only a proxy. The NPU time comes from `smoke_test.py` (step 5).

## Directory structure

<!-- [B] The layout and the answer on the shared vs use-case code (SPEC.md section 5). -->

## 1. Export the training pictures from Blender

The pictures are already in [data/Training_pics](data/Training_pics) (`0000.jpg` … `0100.jpg`, 800×480, all good products). To render them again:

1. Install Blender 5.2. Only to rebuild the scene: an LDraw importer add-on and the LDraw parts library, then import [blender/LEGO_Pattern.ldr](blender/LEGO_Pattern.ldr) (BrickLink Studio source: `LEGO_Pattern.io`).
2. Open [blender/Lego.blend](blender/Lego.blend): Cycles, 800×480 at 100 %, frames 0–100, 24 fps, JPEG quality 90. The belt moves along a NURBS path (action `NurbsPathAction`).
3. Set the output path to `//../data/Training_pics/` (`//` = relative to the `.blend` file).
4. Render → Render Animation (Ctrl+F12), or headless:
   ```bash
   cd use-cases/anomaly
   blender -b blender/Lego.blend -o //../data/Training_pics/#### -s 0 -e 100 -a
   ```

All commands below are bash and run from the root of the repo:
```bash
RG=arc-on-arm; WS=arconarm
az extension add --upgrade --yes --name ml
```

## 2. Create the data asset

[azureml/data.yaml](azureml/data.yaml) uploads the pictures as the data asset `lego-anomaly-good` (version 1). All pictures in the folder must be good ones.
```bash
az ml data create -g $RG -w $WS -f use-cases/anomaly/azureml/data.yaml
```

## 3. Train the model

[azureml/train/train.py](azureml/train/train.py) splits the pictures 70/15/15 % (train/validation/test, seeded), trains the anomalib model, exports `model.onnx` (input `[1, 3, H, W]` RGB 0..1, output the raw anomaly map `[1, 1, H, W]`), sets the threshold 25 % above the highest score of the good validation pictures, and writes `settings.json`, `metrics.json` and a few overlay PNGs. The job ([azureml/train/job.yaml](azureml/train/job.yaml)) runs on serverless GPU (`Standard_NC4as_T4_v3`, 0.658 USD/h) with the public `pytorch/pytorch` image; EfficientAD downloads its teacher weights and Imagenette (≈1.5 GB) at the start.

| Run | Settings | Estimate | Cap |
|---|---|---|---|
| Trial (YAML defaults) | 3000 steps | ≈ 15 min ≈ 0.15–0.20 USD | 45 min ≈ 0.50 USD |
| Full | 70 000 steps | ≈ 70–100 min ≈ 0.8–1.1 USD | 3 h ≈ 2.0 USD |

```bash
# Trial run
JOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $JOB
az ml model create -g $RG -w $WS --name lego-anomaly-onnx --type custom_model \
  --path azureml://jobs/$JOB/outputs/model --tags model=EfficientAd steps=3000

# Full run, later, when the trial works end to end
JOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.max_steps=70000 inputs.max_minutes=150 limits.timeout=10800 --query name -o tsv)

# Another model, same metrics in the same experiment (PatchCore/PaDiM: add resources.instance_type=Standard_E4s_v3)
az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/train/job.yaml \
  --set inputs.model=Stfpm inputs.model_args="backbone=resnet18" inputs.max_steps=10000
```

The model is any class of `anomalib.models` (`inputs.model`), its arguments are `key=value;key=value` (`inputs.model_args`, `-` = none). EfficientAD lowers its learning rate at 95 % of `max_steps`, so the trial is a complete, shorter training. The metrics are in the experiment `lego-anomaly-train` (see [Model choice](#model-choice)).

Local run on a CPU and the tests (Python 3.12 with `torch`, `torchvision` and [azureml/train/requirements.txt](azureml/train/requirements.txt), plus `pytest pyyaml`):
```bash
cd use-cases/anomaly
python azureml/train/train.py --data data/Training_pics --model Stfpm --model-args "backbone=resnet18" \
  --image-size 64,64 --max-steps 5 --output /tmp/out
python -m pytest azureml/tests       # about 2 minutes, includes a short STFPM training
```

## 4. Convert the model for the NPU

The NPU runs only static-shape models with 8 or 16 bit integers. [azureml/model-convert/convert_qnn.py](../../azureml/model-convert/convert_qnn.py) is generic (presets `yolov5`, `anomaly`, `none`). The `anomaly` preset reads the input size from `settings.json`, uses all pictures for the calibration and adds 30 % samples with random solid rectangles: calibrating on good pictures only would clip the range just above the good values, so a real defect could never reach the threshold. It runs the float and the quantized model on the CPU and writes `pearson_min` and `decision_agreement` (same good/anomalous decision) to `settings.json["qnn"]` and to MLflow (experiment `lego-anomaly-quantize`). The job ([azureml/quantize/job.yaml](azureml/quantize/job.yaml)) runs on serverless CPU (`Standard_E4s_v3`, ≈ 10 min ≈ 0.06 USD).

```bash
QJOB=$(az ml job create -g $RG -w $WS -f use-cases/anomaly/azureml/quantize/job.yaml --query name -o tsv)
az ml job stream -g $RG -w $WS --name $QJOB
az ml model create -g $RG -w $WS --name lego-anomaly-qnn --type custom_model \
  --path azureml://jobs/$QJOB/outputs/model
```

Locally: `python azureml/model-convert/convert_qnn.py --model DIR --images use-cases/anomaly/data/Training_pics --preset anomaly --output out/` (requirements in [azureml/model-convert/requirements.txt](../../azureml/model-convert/requirements.txt)).

## 5. Deploy the endpoint

The endpoint `lego-anomaly` ([azureml/deployment](azureml/deployment)) runs 4 instances on the NPU (`gpuinstancetype`) with the scoring script [azureml/scoring/score_anomaly_qnn.py](azureml/scoring/score_anomaly_qnn.py) and the model-agnostic environment image `localhost:5000/arm-yolo-env-qnn:1` (built as in [azureml-readme.md](../../azureml/azureml-readme.md#deploy-a-model-to-the-qualcomm-npu)). The 4 instances need all NPU slots, so the old `yolov5-qnn` endpoint is deleted first.

```bash
# 1. Free the NPU slots; wait until no qnn-yolov5-qnn-* pod is left in the namespace default
az ml online-endpoint delete -g $RG -w $WS --name yolov5-qnn --yes
kubectl get pods -n default | grep yolov5-qnn
# 2. Endpoint and deployment
az ml online-endpoint create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/endpoint.yaml
az ml online-deployment create -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/deployment.yaml --all-traffic
# 3. Smoke test: 20 good pictures must give no box (the key stays in the environment)
URL=$(az ml online-endpoint show -g $RG -w $WS -n lego-anomaly --query scoring_uri -o tsv)
EDGE_ENDPOINT_KEY=$(az ml online-endpoint get-credentials -g $RG -w $WS -n lego-anomaly --query primaryKey -o tsv) \
  python use-cases/anomaly/azureml/smoke_test.py --url $URL --images use-cases/anomaly/data/Training_pics --count 20 --expect-normal
```

`smoke_test.py` (standard library only) prints per picture the `anomaly_score` (≥ 0.5 = anomalous), the boxes, the round trip and the NPU inference time, then the averages. For your own test picture use `--images test.jpg` without `--expect-normal`; to see the defects in red on the video, use it as the source of the app (step 6).

Update the model: with 4 of 4 NPU slots a rolling update fails with `OutOfQuota`, so scale down first, then update (back to 4/4, takes the latest model):
```bash
az ml online-deployment update -g $RG -w $WS -e lego-anomaly -n qnn --set scale_settings.min_instances=1 scale_settings.max_instances=1
az ml online-deployment update -g $RG -w $WS -f use-cases/anomaly/azureml/deployment/deployment.yaml
```
A changed `instance_type` needs delete and create. The first start of each instance takes tens of seconds (QNN graph finalization).

## 6. Run the processing program

<!-- [B] SPEC.md section 7: wiring of the LEGO HAT, run on the board, test picture, web page, settings, tests. -->

## Retrain with real camera pictures

The renders are not camera pictures. After the assembly: save 150–300 camera pictures of good products over several laps, upload them as `lego-anomaly-good` version 2 (change `version` and `path` in [azureml/data.yaml](azureml/data.yaml)), train (step 3), quantize with them as calibration pictures (step 4) and update the deployment (step 5). Pictures of the real system are not committed to the repo.

## Troubleshooting

### Azure ML and the endpoint

- **The job can't pull its image**: the jobs use public Docker Hub images (`pytorch/pytorch`, `python:3.12-slim`) without a container registry. If serverless compute can't pull them, build an Azure ML environment from the same image instead.
- **Training fails at the start**: EfficientAD downloads its teacher weights and Imagenette; check the job log (`az ml job stream`) for network errors and resubmit.
- **`good_test_max` ≥ 0.5 or false defects on good pictures**: train longer (full run) or raise `--threshold-margin` (add it to the `command` of the job).
- **The deployment doesn't start**: `az ml online-deployment get-logs -g $RG -w $WS -e lego-anomaly -n qnn`. The scoring script has no CPU fallback, so an operator the NPU doesn't support fails in `init()`.
- **`OutOfQuota` at an update**: scale down first (step 5); `kubectl get pods -n default` shows the pods holding the NPU.

### Edge app and the LEGO HAT

<!-- [B] -->
