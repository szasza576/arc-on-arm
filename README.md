# DISCLAIMER
The project is only for educational purposes and definitely NOT FOR PRODUCTION. Some of the steps are completely against of standard security principles (running container in privilege). There is no warranty and no SLA. Nobody takes responsibility to this concept. You get it as it is and you can use it on your own.

The project is not supported, endorsed or encouraged by Microsoft. This is an independent personal (likely opinionated) project to demonstrate possible capabilities.

# Introduction
This project helps to deploy the Arc extensions on ARM64 boards. In some cases, it reaches the goal by QEMU emulator (running x86-64 binaries on ARM64) and in some cases it rebuilds some images.

More detailed description can be found here: https://clidee.eu/2024/05/27/azureml-extension-on-arm64/

# The old ARM board
The concept is tested on a [Radxa Rock5B](https://radxa.com/products/rock5/5b/) (aka. OKDO Rock5B) board because of the following reasons:
- CPU: Rockchip RK3588 CPU with 8 cores (4x Cortex-A76 and 4x Cortex-A55)
- Memory: 16GB (more than enough to host several apps)
- eMMC and M2 options for fast storage (Arc is sensitive to has storage). You will need at least 64GB of storage but more is always better. MicroSD card might be too slow for this use-case.
- and most importantly an 6 TOPS NPU (Neural Processing Unit) --> an AI accelerator.

You can read a detailed review about the board on [CNX Software's blog](https://www.cnx-software.com/2022/01/09/rock5-model-b-rk3588-single-board-computer/). Nevertheless there are other boards from different vendors with this SoC with similar capabilities.

[![Rock5B](./img/Rock5B.jpg)](./img/Rock5B.jpg)

What about Raspberry PI (or other ARM)??? Well, I didn't tested it but I guess it shall work on an RPi-5 with 8GB memory as well. I will test it later if I have some spare time. For the AzureML, I strongly suggest to use an AI accelerator what the RPi is short of.

# The new ARM board
I bought a [Particle Tachyon](https://docs.particle.io/reference/datasheets/tachyon/tachyon-datasheet/) board during their Kickstart project and now (2 years later :)) the Ubuntu support is mature enough and I also had time to leverage its potential.

Why the Tachyon? Because it has a 12TOPS NPU and it has a built in 5G modem so it can be a perfect edge server for these use-cases.

The models are trained in Azure Machine Learning and run on the board's Qualcomm NPU, in containers, on a K3s cluster that is going to be connected to Azure with Azure Arc.

The major improvement is that the Tachyon does everything in this setup: it takes the pictures with a USB camera, runs the model inference and controls the LEGO motors (up to 4) through a LEGO HAT on its 40-pin header. Previously the use-cases required dedicated GPU accelerated notebook for inference and a Raspberry Pi for the image collection or the LEGO control. In addition, the Tachyon is equipped with a 5G modem so a fully edge solution can be implemented without a WiFi dependency.

The guide walks you through the base infrastructure, the Azure setup and the use cases as well.

You will need an NVME storage to store the container images because the onboard EMMC isn't fast enough. You can use the [PCIe NVMe HAT](https://developer.particle.io/tachyon/device-details/pcie#connecting-pcie-devices).

The 8GB of memory is just enough for the purpose so we will activate swap as well which will be placed on the SSD.

# Use cases
The same base setup will be used to implement 3 different use-cases which are the following:

| Use case | Description | Status |
|----------|-------------|--------|
| [Iotrains](use-cases/iotrains) | A LEGO train carries a camera and the AI model finds the LEGO minifigures in its pictures. Based on [arc-iotrains](https://github.com/szasza576/arc-iotrains). | planned |
| [AI-factory](use-cases/ai-factory) | A LEGO conveyor belt carries LEGO shapes. The AI model recognizes them in the camera picture and the sorter arm separates them by colour or length. | planned |
| [Anomaly](use-cases/anomaly) | Uses the same conveyor belt. An anomaly model (EfficientAD-S, anomalib) is trained only on good pictures exported from the digital twin of the belt; its heatmap shows any defect on the running belt. Trained and quantized in Azure ML, runs on the NPU. | in progress |

# Basic setup

## Node deployment
- Base OS installation:
  - Rock5B: Install an Ubuntu on the Rock5B board. I used [Joshua's solution](https://github.com/Joshua-Riek/ubuntu-rockchip).
  - Tachyon: Install the Ubuntu 24.04 on your Tachyon SBC. Follow the [official installation guide](https://developer.particle.io/tachyon/setup/install-setup).

- Setup a fix IP address (run it on ARM board) (Just an example for the Ethernet on Rock5B):
  ```bash
  if [ -z ${MasterIP+x} ]; then MasterIP="192.168.0.190"; fi
  
  sudo tee /etc/netplan/10-basic-config.yaml<<EOF
  network:
    ethernets:
      enP4p65s0:
        dhcp4: false
        dhcp6: false
        addresses:
          - ${MasterIP}/24
        routes:
          - to: default
            via: 192.168.0.1
        nameservers:
          addresses:
            - 192.168.0.1
    version: 2
  EOF
  
  sudo netplan apply
  ```

## Storage on the NVMe SSD
> **IMPORTANT This wipes the whole SSD and deletes the existing Docker images and containers.**
```bash
curl -sL https://raw.githubusercontent.com/szasza576/arc-on-arm/master/base-infra/nvme-storage-setup.sh | sudo WipeNvme=yes bash
```
The [script](base-infra/nvme-storage-setup.sh) creates one partition, mounts it to `/var/lib/containerd` and bind mounts its subfolders to `/var/lib/docker` and `/var/lib/rancher` (K3s). Running it again without `WipeNvme=yes` keeps the data.

## Kubernetes cluster installation
You can install full Kubernetes but on such a small device the minimalist K3s is also fine. The full Kubernetes setup uses Calico, NFS provider and MetalLB as base services. The K3s is more minimalistic and it uses local-storage and servicelb. The 2 works a bit differently. The Tachyon has only 8GB of memory where ~7.1GB is free so the K3s setup is preferred on there to minimize the overhead.

Setup Kubernetes cluster (run it on ARM board):
```bash
sudo apt update
sudo apt install -y curl
# Full Kubernetes
# curl -sL https://raw.githubusercontent.com/szasza576/arc-on-arm/master/base-infra/kubernetes-setup.sh | sudo bash
# K3s
curl -sL https://raw.githubusercontent.com/szasza576/arc-on-arm/master/base-infra/k3s-minimal-setup.sh | sudo bash
```

The [K3s script](base-infra/k3s-minimal-setup.sh) installs a minimal single node K3s with its bundled components only: Flannel, ServiceLB (LoadBalancer), local-storage and metrics-server. Traefik is disabled, so there is no ingress controller: publish the services with `type: LoadBalancer`, each on its own port of the board. It also creates a swap file on the SSD and installs the NPU device plugin.

The script copies the kubeconfig to `~/.kube/config` and sets `KUBECONFIG` in `~/.bashrc`. Log out and in again after the first run, then `kubectl` works without `sudo`.

Optionally you can change the following variables, for example `curl -sL <URL of the script> | sudo SwapSize=8G bash`:

| Variable | Default | Description |
|----------|---------|-------------|
| `K3sVersion` | `v1.37.4+k3s1` | K3s version |
| `PodCIDR` | `172.18.0.0/16` | Pod network. Docker uses `172.17.0.0/16` by default, don't overlap with it. |
| `ServiceCIDR` | `172.19.0.0/16` | Service network |
| `SwapSize` | `16G` | Swap file size, `0` = no swap |
| `SwapFile` | `/var/lib/containerd/swapfile` | Location of the swap file |
| `RepoUrl` | `https://raw.githubusercontent.com/szasza576/arc-on-arm/main` | Source of the device plugin manifest, change it to use another branch |

To change `PodCIDR` or `ServiceCIDR` of an existing cluster, remove it first with `k3s-uninstall.sh`. This deletes the cluster and its volumes.

Copy the kubeconfig file (`~/.kube/config`) to your management computer. In case of K3s replace `127.0.0.1` in the copy with the LAN address of the board. Give the board a fixed address, because the server certificate contains it. If the address changes then run the script again.

K3s renews the client certificate about once a year and does not update `~/.kube/config`: run the script again if it expires.

## NPU
Using a special hardware accelerator requires Kubernetes to attach the device to the container. This can be resolved by a "device plugin". The [device plugin](base-infra/qnn-device-plugin.yaml) gives the NPU to the pods without privileged mode. Request it like this:
```yaml
resources:
  limits:
    nvidia.com/gpu: 1
```
The name is not a mistake: the instance types of Azure ML accept only `nvidia.com/gpu` as accelerator and the Tachyon has no NVIDIA GPU. Up to 5 pods can share the NPU (one NPU process per pod), this is the limit of the hardware. The matching Azure ML instance type is [aml_gpu_instance.yaml](azureml/aml_gpu_instance.yaml); it can be applied once the Azure ML extension is installed.

The NPU (Hexagon HTP v68) runs only models with static shapes, quantized to 8 or 16 bit.

### Test the NPU
Build the [test image](base-infra/npu-test/Dockerfile) (ONNX Runtime with the Qualcomm QNN Execution Provider), import it to K3s and run it on the board:
```bash
sudo docker build -t npu-test:latest https://github.com/szasza576/arc-on-arm.git#main:base-infra/npu-test
sudo docker save npu-test:latest | sudo k3s ctr images import -
kubectl apply -f https://raw.githubusercontent.com/szasza576/arc-on-arm/main/base-infra/npu-test/npu-test.yaml
kubectl wait --for=condition=complete job/npu-test --timeout=180s
kubectl logs job/npu-test
kubectl delete job npu-test
```
The end of the log shall be `OK: the model ran on the NPU`.

## Azure setup and Arc connectivity
Attaching the node with Arc is easy as ARM is supported by Arc so this is just following the [documentation](https://learn.microsoft.com/en-us/azure/azure-arc/kubernetes/system-requirements).

Before starting check if your cluster is the active context and switch if necessary:
```powershell
kubectl config get-contexts

kubectl config use-context <YourClusterName>
```

```powershell
$ResourceGroup="arc-on-arm"
$ClusterName="tachyon"
$Location="westeurope"

az group create --name $ResourceGroup --location $Location

az connectedk8s connect `
  --name $ClusterName `
  --resource-group $ResourceGroup
```

## QEMU emulator
Deploy the QEMU emulator. Credits go to [@tonistiigi](https://github.com/tonistiigi) for his great [binfmt](https://github.com/tonistiigi/binfmt) work.

> **Use QEMU v8.1.5, don't upgrade it.** The storage initializer of AzureML crashes with the newer versions (v9.2.0, v9.2.2, v10.0.4, v10.1.3 and v10.2.3 all failed), hence the models can't be deployed.

```bash
kubectl apply -f https://raw.githubusercontent.com/szasza576/arc-on-arm/main/base-infra/multiarch.yaml
```

Normally this shall run only once after restart but I experienced that sometimes it de-register hence a cronjob will re-register the module in every 5 minutes.

## Local Docker registry
We will rebuild some images and hence we need a local Docker registry. Note that, we will use the "localhost" name so this will work with only single node clusters. If you are setting up a multi-node cluster then you need to run the Registry service in a proper way.

Run these commands on the ARM board:
```bash
sudo mkdir /mnt/registry
sudo chown $(id -u):$(id -g) /mnt/registry
docker run -d -p 5000:5000 -v /mnt/registry:/var/lib/registry --restart unless-stopped --name myregistry registry:2
```

# Deploy the extensions
The base setup is ready and the extensions can be deployed independently.
## AzureML extension
Read the [AzureML extension readme](./azureml/azureml-readme.md) for the details about the deployment.

# Uninstall
You can uninstall the extensions in the normal way via the Portal.

To uninstall the patcher components just delete the namespaces and optionally restart the node (to remove QEMU):
```bash
kubectl delete ns qemu
kubectl delete ns aml-patcher
sudo reboot
```

# Troubleshoot
## Insufficient nvidia.com/gpu on the Tachyon
If the pods are Pending with this message then check that `/dev/fastrpc-cdsp` exists. Sometimes the kernel can't start the compute DSP at boot. The `npu-start` service retries it, see `journalctl -u npu-start`.

## Permission denied for /etc/rancher/k3s/k3s.yaml
`KUBECONFIG` is not set. Log out and in again, or run `export KUBECONFIG=~/.kube/config` (also needed in scripts started by cron or systemd).

## Dead Kubernetes after restart
Despite of disabling the swap service, it comes back sometimes. Kubelet doesn't start if the swap is active.

Run these to disable the swap again:
```bash
sudo systemctl disable swapfile.swap
sudo systemctl stop swapfile.swap
```

Once it is done then Kubelet comes back to service and Kubernetes will be available in 1-2 minutes.