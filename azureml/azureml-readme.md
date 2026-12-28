# AzureML extension

> **Status (extension version 1.1.119, December 2026):** the stock extension starts on ARM64 without the relayserver rebuild and without the patchers if the [QEMU emulator](../README.md#qemu-emulator) is deployed. Prometheus and kube-state-metrics have native ARM64 images now. The other AzureML components are still x86-64 only and run in QEMU. Model deployment works too: the storage initializer downloaded a 37 MB model in about 80 seconds with its default 100m CPU limit, without the storage patcher. The patcher may still help with larger models.
>
> Skip the next two sections and go to [Deploy Azure ML extension](#deploy-azure-ml-extension). They are kept for older versions.

## Rebuild relayserver
The relayserver component uses a C# code and hence that container shall be rebuilt with ARM64 specific .NET framework.

Build ARM64 container for relayserver and push to the local repository (run it on the ARM board):
```bash
docker build -t localhost:5000/azureml/amlarc/docker/relayserver:1.1.119 https://github.com/szasza576/arc-on-arm.git#main:azureml/relayserver
docker push localhost:5000/azureml/amlarc/docker/relayserver:1.1.119
```

## Extension patchers
There is a set of patcher scripts which helps you to easily change the images to ARM64 images. This runs in the background and do the patching when needed.

Deploy the patcher tools:
```powershell
kubectl apply -f https://raw.githubusercontent.com/szasza576/arc-on-arm/main/azureml/aml-patcher/aml-patcher.yaml
```

## Deploy Azure ML extension
Now you can deploy the Azure ML extension as written in the documentation.

Register the necessary resource providers. Shall run only once per subscription.
```powershell
az provider register --namespace Microsoft.KubernetesConfiguration --wait
az provider register --namespace Microsoft.MachineLearningServices --wait
az provider register --namespace Microsoft.Relay --wait
```

You can use the portal and add the extension or you can use the following Azure CLI command. Only the inference is enabled, the training isn't needed on the board:
```powershell
$ResourceGroup="arc-on-arm"
$Location="westeurope"
$ClusterName="rock5b"
$AMLExtName="azureml"

az k8s-extension create `
  --name $AMLExtName `
  --cluster-name $ClusterName `
  --resource-group $ResourceGroup `
  --extension-type Microsoft.AzureML.Kubernetes `
  --config enableInference=True `
           inferenceRouterServiceType=LoadBalancer `
           allowInsecureConnections=True `
           inferenceLoadBalancerHA=False `
  --cluster-type connectedClusters  `
  --scope cluster
```

The deployment takes about 6-10 minutes. Check the pods with `kubectl get pods -n azureml`. All of them shall be Running, only the healthcheck is Completed.

These errors are normal during the installation:
- `healthcheck`: `E45006 Failed to validate or update instancetype` and `azureml-fe not found`. It runs before the components are installed.
- `healthcheck`: `Failed to refresh logging info` and Kusto errors. It can't upload its own logs to Microsoft.
- `inference-operator-controller-manager`: a few restarts until the `azureml-fe` service gets its LoadBalancer IP.

## Attach the cluster to the AzureML workspace
This steps requires an already deployed AzureML workspace. You shall deploy it before proceeding here.

The following commands will attach the Arc enabled Kubernetes cluster to the AzureML workspace as a Kubernetes cluster. You can achieve it on the portal as well and with the below commands as well.

Create an idetity for the cluster:
```powershell
$ArcMLExtIdentityName="rock5b-identity"

az identity create `
  --name $ArcMLExtIdentityName `
  --resource-group $ResourceGroup

$AMLExtIdentityID=$(az identity show `
    --name  $ArcMLExtIdentityName `
    --resource-group $ResourceGroup `
    --query id `
    --output tsv)
```
Do the attachment:
```powershell
$MLWorkspaceName="armtesting"

# Install the "ml" Azure CLI extension if not done yet. Shall run only once.
az extension add --upgrade --yes --name ml

$ArcK8sID=$(az connectedk8s show `
    --name $ClusterName `
    --resource-group $ResourceGroup `
    --query id `
    --output tsv)

az ml compute attach `
  --resource-group $ResourceGroup `
  --workspace-name $MLWorkspaceName `
  --type Kubernetes `
  --name $ClusterName-compute `
  --resource-id $ArcK8sID `
  --identity-type UserAssigned `
  --user-assigned-identities $AMLExtIdentityID
```

## Pull the storage initializer image
The model deployment starts with the `mir-storageinitializer` init container. Its image index lists only amd64, so containerd on ARM64 refuses to pull it (`no match for platform in manifest`). Pull the amd64 manifest by digest and give it the expected name. Run it on the ARM board (K3s; on other clusters use `sudo ctr` instead of `sudo k3s ctr`):
```bash
IMAGE=mcr.microsoft.com/azureml/amlarc/docker/mir-storageinitializer
DIGEST=sha256:4bab393fa3c20922378f55159259840936590dffd19d374e646e4c3e1da47f61
sudo k3s ctr -n k8s.io images pull --platform linux/amd64 $IMAGE@$DIGEST
sudo k3s ctr -n k8s.io images tag $IMAGE@$DIGEST $IMAGE:20250602
```
The tag belongs to extension version 1.1.119. You can check the tag in use with `kubectl get cm inferenceoperator-config -n azureml -o yaml`. Repeat the commands if Kubernetes removes the image (e.g. the disk is full).

## Deploy a model to the Qualcomm NPU
This example runs a YOLOv5 model on the NPU of a Particle Tachyon. The [NPU device plugin](../README.md#npu) shall be deployed first.

1. Create the instance type: `kubectl apply -f azureml/aml_gpu_instance.yaml`
2. Convert the ONNX model with the generic converter [model-convert](model-convert/convert_qnn.py) (preset `yolov5`: static 640×640 input, letterbox, only the three raw heads) and register it in AzureML as `lego-yolov5-qnn` (register the `model-qnn` folder: the scoring script looks in its `model` subfolder). The scoring script reads `model.qdq.onnx`, `labels.json` and `settings.json` from the model folder. Locally (`pip install -r azureml/model-convert/requirements.txt`), with the AutoML model folder and 50-100 pictures of the real environment:
   ```bash
   python azureml/model-convert/convert_qnn.py --model ./model --images ./calibration-pictures --preset yolov5 --output ./model-qnn/model
   ```
   Or as a serverless CPU job, with the float model and the pictures registered in AzureML:
   ```powershell
   az ml job create -g $ResourceGroup -w $MLWorkspaceName -f azureml/model-convert/job.yaml --set inputs.onnx_model.path=azureml:my-yolo-onnx@latest inputs.calibration_data.path=azureml:my-yolo-pictures@latest inputs.preset=yolov5
   ```
   The other presets and options: `python azureml/model-convert/convert_qnn.py --help`. Tests: `cd azureml/model-convert && python -m pytest`.
3. Build and push the environment image on the board:
   ```bash
   docker build -t localhost:5000/arm-yolo-env-qnn:1 azureml/arm-yolo-env-qnn
   docker push localhost:5000/arm-yolo-env-qnn:1
   ```
4. Create the endpoint and the deployment:
   ```powershell
   az ml online-endpoint create -f azureml/deployment-qnn/endpoint.yaml -g $ResourceGroup -w $MLWorkspaceName
   az ml online-deployment create -f azureml/deployment-qnn/deployment.yaml --all-traffic -g $ResourceGroup -w $MLWorkspaceName
   ```

The endpoint name and the compute name (`tachyon-compute`) are in [endpoint.yaml](deployment-qnn/endpoint.yaml). Change them if yours are different.

The number of the instances is set by `min_instances` and `max_instances` in [deployment.yaml](deployment-qnn/deployment.yaml). `instance_count` has no effect.

Note: `az ml online-deployment update` silently ignores a changed `instance_type`. Delete and create the deployment again to change it.

# Troubleshoot
## I get ImgPullError
This repo is not continuously updated and if Azure updates the versions then it will fall out of sync. Please update the version numbers in the relevant files or open an issue here so I'm notified.
## Model inference timeout
You can deploy AI models with the default Azure ML environment but those are based on x86-64 codes and hence those will run within a QEMU emulated environment. It means it will be extremely slow.

You need to create an ARM64 environment image in AzureML and upload it to the AzureML's registry. It is important to build the whole image what AzureML can import. If you also specify a conda file then AzureML tries to build the image and of course it cannot deal with ARM64 images so it will fail. I will create a guide about this.

Just as a reference: running a Yolov5 on a weak notebook with [Nvidia 940m](https://www.techpowerup.com/gpu-specs/geforce-940m.c2643) takes 150 ms to score an image. The same model can be deployed here but will run on CPU due to lacking Nvidia card* and also it runs inside QEMU and it takes 100 seconds (yes sec, not ms) to score.

*As the Rock5B has an PCIe 3.0 x4 M.2. connector hence it is possible to attach an Nvidia card to it ... but we will use its internal AI accelerator in the next round.
