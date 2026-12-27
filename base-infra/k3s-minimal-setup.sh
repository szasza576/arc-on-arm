#!/usr/bin/env bash
# Particle Tachyon (Ubuntu 24.04, arm64) - minimal single node K3s with swap and the NPU device plugin.
# Only the components bundled with K3s are used: containerd, Flannel, ServiceLB (LoadBalancer),
# local-storage (default StorageClass) and metrics-server. Traefik (ingress) is disabled.
#
# Run nvme-storage-setup.sh first to keep the images, the cluster data and the swap file on the SSD.
#
# Usage: curl -sL https://raw.githubusercontent.com/szasza576/arc-on-arm/main/base-infra/k3s-minimal-setup.sh | sudo bash
# Every variable can be overridden: curl -sL ... | sudo SwapSize=8G bash

set -euo pipefail

if [ -z ${K3sVersion+x} ]; then K3sVersion="v1.37.4+k3s1"; fi
# Docker's default network is 172.17.0.0/16, so the cluster networks must not overlap with it.
if [ -z ${PodCIDR+x} ]; then PodCIDR="172.18.0.0/16"; fi
if [ -z ${ServiceCIDR+x} ]; then ServiceCIDR="172.19.0.0/16"; fi
if [ -z ${SwapSize+x} ]; then SwapSize="16G"; fi                               # "0" = no swap
if [ -z ${SwapFile+x} ]; then SwapFile="/var/lib/containerd/swapfile"; fi      # on the NVMe SSD
# The device plugin manifest is downloaded from here. Change "main" to use another branch.
if [ -z ${RepoUrl+x} ]; then RepoUrl="https://raw.githubusercontent.com/szasza576/arc-on-arm/main"; fi

if [ -z "${SUDO_USER:-}" ]; then echo "Run this script with sudo as a normal user." >&2; exit 1; fi


# 1. Swap
if [ "$SwapSize" != "0" ]; then
  if [ "$(stat -c %s "$SwapFile" 2>/dev/null || echo 0)" != "$(numfmt --from=iec "$SwapSize")" ]; then
    swapoff "$SwapFile" 2>/dev/null || true
    rm -f "$SwapFile"
    fallocate -l "$SwapSize" "$SwapFile"
    chmod 600 "$SwapFile"
    mkswap "$SwapFile"
  fi
  grep -qE "^${SwapFile}[[:space:]]" /etc/fstab || echo "$SwapFile  none  swap  sw,nofail  0  0" >> /etc/fstab
  swapon --show=NAME --noheadings | grep -qxF "$SwapFile" || swapon "$SwapFile"
fi


# 2. K3s configuration
mkdir -p /etc/rancher/k3s
cat > /etc/rancher/k3s/config.yaml <<EOF
cluster-cidr: "$PodCIDR"
service-cidr: "$ServiceCIDR"
disable:
  - traefik
EOF

# Let the pods use the swap: Burstable pods get a share proportional to their memory request
mkdir -p /var/lib/rancher/k3s/agent/etc/kubelet.conf.d
cat > /var/lib/rancher/k3s/agent/etc/kubelet.conf.d/50-swap.conf <<EOF
apiVersion: kubelet.config.k8s.io/v1beta1
kind: KubeletConfiguration
failSwapOn: false
memorySwap:
  swapBehavior: LimitedSwap
EOF


# 3. Install K3s (re-running it updates the version and the configuration, but the CIDRs of an
#    existing cluster cannot be changed: run k3s-uninstall.sh first)
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION="$K3sVersion" INSTALL_K3S_FORCE_RESTART=true sh -

export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
kubectl completion bash > /etc/bash_completion.d/kubectl

# Copy the kubeconfig to the home of the user. The kubectl of K3s looks there only if KUBECONFIG is set.
mkdir -p "/home/$SUDO_USER/.kube"
cp -f /etc/rancher/k3s/k3s.yaml "/home/$SUDO_USER/.kube/config"
chown -R "$SUDO_USER:" "/home/$SUDO_USER/.kube"
grep -q "KUBECONFIG=" "/home/$SUDO_USER/.bashrc" || echo 'export KUBECONFIG=$HOME/.kube/config' >> "/home/$SUDO_USER/.bashrc"


# 4. Wait for the bundled components (K3s deploys them in the background)
wait_for() {   # <command...>: retry for up to 5 minutes
  for _ in $(seq 60); do
    if "$@" >/dev/null 2>&1; then return 0; fi
    sleep 5
  done
  echo "Timeout: $*" >&2
  return 1
}
wait_for kubectl wait --for=condition=Ready node --all --timeout=5s
for d in coredns local-path-provisioner metrics-server; do
  wait_for kubectl -n kube-system rollout status "deployment/$d" --timeout=5s
done


# 5. NPU
#    The kernel starts the compute DSP (cdsp) at boot, but sometimes it times out ("a300000.remoteproc: start
#    timed out") and /dev/fastrpc-cdsp is missing. A later start works, so this service retries it.
cat > /usr/local/sbin/npu-start.sh <<'EOF'
#!/bin/bash
Firmware=$(grep -ls cdsp /sys/class/remoteproc/*/firmware | head -1)
if [ -z "$Firmware" ]; then echo "No compute DSP found."; exit 1; fi
State="$(dirname "$Firmware")/state"
for i in $(seq 12); do
  if [ -c /dev/fastrpc-cdsp ]; then echo "The NPU is ready."; exit 0; fi
  sleep 10     # the start attempt of the kernel may still be running
  if [ "$(cat "$State")" = "offline" ]; then echo "Starting the compute DSP (attempt $i)"; echo start > "$State"; sleep 2; fi
done
echo "The compute DSP did not start."
exit 1
EOF
chmod 755 /usr/local/sbin/npu-start.sh
cat > /etc/systemd/system/npu-start.service <<'EOF'
[Unit]
Description=Start the Qualcomm compute DSP (NPU) if the kernel could not start it at boot

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/npu-start.sh

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable npu-start.service
systemctl restart npu-start.service || echo "WARNING: the NPU is not available, see: journalctl -u npu-start" >&2

kubectl label node --all accelerator=qualcomm-htp-v68 --overwrite
kubectl apply -f "$RepoUrl/base-infra/qnn-device-plugin.yaml"
kubectl -n kube-system rollout status daemonset/qnn-device-plugin --timeout=300s

kubectl get nodes -o wide
kubectl get pods -A
echo "Done. Log out and in again to use kubectl without sudo."
