#!/usr/bin/env bash
# Particle Tachyon - put the container storage on the NVMe SSD.
#   /dev/nvme0n1p1 (ext4, label "containerd")  -> /var/lib/containerd
#   /var/lib/containerd/docker  (bind mount)   -> /var/lib/docker
#   /var/lib/containerd/rancher (bind mount)   -> /var/lib/rancher   (K3s: images, cluster data, local-storage volumes)
#
# Run it BEFORE kubernetes-setup.sh or k3s-minimal-setup.sh
#
# DESTRUCTIVE on the first run: the whole NVMe disk is repartitioned and the previous content of
# /var/lib/containerd and /var/lib/docker is deleted (not copied). The wipe only happens with WipeNvme=yes.
# Re-running it on an already prepared disk is safe (no format).
#
# Usage: sudo WipeNvme=yes bash ./nvme-storage-setup.sh

set -euo pipefail

if [ -z ${NvmeDisk+x} ]; then NvmeDisk="/dev/nvme0n1"; fi
if [ -z ${WipeNvme+x} ]; then WipeNvme="no"; fi
FsLabel="containerd"
Part="${NvmeDisk}p1"

if [ "$(id -u)" -ne 0 ]; then echo "Run this script with sudo." >&2; exit 1; fi

# K3s data on the root disk would be hidden (or lost) by the new mount
if ! mountpoint -q /var/lib/rancher && [ -n "$(ls -A /var/lib/rancher 2>/dev/null)" ]; then
  echo "/var/lib/rancher already has content on the root disk. Uninstall K3s first (k3s-uninstall.sh) and remove the directory." >&2
  exit 1
fi


# 1. Partition + format (only if the disk is not prepared yet)
if [ "$(blkid -s LABEL -o value "$Part" 2>/dev/null)" != "$FsLabel" ]; then
  if [ "$WipeNvme" != "yes" ]; then
    echo "$Part is not an ext4 '$FsLabel' partition. Re-run with WipeNvme=yes to wipe $NvmeDisk." >&2
    lsblk -o NAME,SIZE,FSTYPE,LABEL "$NvmeDisk" >&2
    exit 1
  fi
  if lsblk -no MOUNTPOINTS "$NvmeDisk" | grep -q .; then
    echo "$NvmeDisk has mounted partitions, refusing to wipe." >&2
    exit 1
  fi
  wipefs -a "$NvmeDisk"
  parted -s "$NvmeDisk" mklabel gpt mkpart containerd ext4 1MiB 100%
  udevadm settle
  mkfs.ext4 -F -L "$FsLabel" "$Part"
fi
Uuid=$(blkid -s UUID -o value "$Part")


# 2. Stop the container runtimes and drop the old content (it is not migrated)
systemctl stop docker.socket docker.service containerd.service || true
mountpoint -q /var/lib/docker || rm -rf /var/lib/docker
mountpoint -q /var/lib/containerd || rm -rf /var/lib/containerd
mkdir -p /var/lib/containerd /var/lib/docker /var/lib/rancher


# 3. Persistent mounts. nofail keeps the board bootable without the SSD; the systemd drop-ins below
#    stop the runtimes from starting (and writing to the root disk) when the SSD is not mounted.
sed -i '/^# Container storage on the NVMe SSD/d; \#[[:space:]]/var/lib/containerd[[:space:]]#d; \#[[:space:]]/var/lib/docker[[:space:]]#d; \#[[:space:]]/var/lib/rancher[[:space:]]#d' /etc/fstab
cat >> /etc/fstab <<EOF
# Container storage on the NVMe SSD (nvme-storage-setup.sh)
UUID=$Uuid  /var/lib/containerd  ext4  defaults,noatime,nofail  0  2
/var/lib/containerd/docker  /var/lib/docker  none  bind,nofail,x-systemd.requires-mounts-for=/var/lib/containerd  0  0
/var/lib/containerd/rancher  /var/lib/rancher  none  bind,nofail,x-systemd.requires-mounts-for=/var/lib/containerd  0  0
EOF
systemctl daemon-reload
mountpoint -q /var/lib/containerd || mount /var/lib/containerd
mkdir -p /var/lib/containerd/docker /var/lib/containerd/rancher
mountpoint -q /var/lib/docker || mount /var/lib/docker
mountpoint -q /var/lib/rancher || mount /var/lib/rancher

write_dropin() {   # <service> <mount points>
  mkdir -p "/etc/systemd/system/$1.service.d"
  cat > "/etc/systemd/system/$1.service.d/10-nvme-storage.conf" <<EOF
[Unit]
RequiresMountsFor=$2
EOF
}
write_dropin containerd "/var/lib/containerd"
write_dropin docker "/var/lib/containerd /var/lib/docker"
write_dropin k3s "/var/lib/containerd /var/lib/rancher"
systemctl daemon-reload


# 4. Start the runtimes again and check where the data goes
systemctl start containerd.service docker.socket docker.service
findmnt /var/lib/containerd
findmnt /var/lib/docker
findmnt /var/lib/rancher
