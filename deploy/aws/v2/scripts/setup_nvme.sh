#!/usr/bin/env bash
# Discover and mount the ephemeral EC2 NVMe instance-store volume on /var/lib/pdfx/scratch.
# Uses /sys/block/*/device/model instead of brittle device numbering (nvme0 vs nvme1).
set -euo pipefail

MOUNT_POINT="${PDFX_SCRATCH_DIR:-/var/lib/pdfx/scratch}"
mkdir -p "${MOUNT_POINT}"

if mountpoint -q "${MOUNT_POINT}"; then
  chown pdfx-api:pdfx "${MOUNT_POINT}"
  chmod 0770 "${MOUNT_POINT}"
  exit 0
fi

NVME_DEV=""
for model_file in /sys/block/nvme*/device/model; do
  [[ -r "${model_file}" ]] || continue
  model="$(tr -d '\0' < "${model_file}" | xargs)"
  if [[ "${model}" == *"Amazon EC2 NVMe Instance Storage"* ]]; then
    dev_name="$(basename "$(dirname "$(dirname "${model_file}")")")"
    candidate="/dev/${dev_name}"
    if [[ -b "${candidate}" ]] && ! lsblk -no MOUNTPOINT "${candidate}" | grep -q '[^[:space:]]'; then
      NVME_DEV="${candidate}"
      break
    fi
  fi
done

if [[ -n "${NVME_DEV}" ]]; then
  if ! blkid "${NVME_DEV}" >/dev/null 2>&1; then
    mkfs.ext4 -F -m 1 -L pdfx-scratch "${NVME_DEV}"
  fi
  mount -o noatime,nodiratime "${NVME_DEV}" "${MOUNT_POINT}"
  echo "Mounted ephemeral NVMe ${NVME_DEV} at ${MOUNT_POINT}"
else
  echo "No unmounted EC2 NVMe instance store found; using root volume directory ${MOUNT_POINT}"
fi

chown pdfx-api:pdfx "${MOUNT_POINT}"
chmod 0770 "${MOUNT_POINT}"
