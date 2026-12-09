#!/usr/bin/env bash
# Provision a lean, hardened PDFX v2 always-on GPU AMI (Ubuntu 24.04 DLAMI + CUDA + Rust + Docling 2.156).
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
SRC="/tmp/pdfx-src"
PDFIUM_RELEASE_TAG="${PDFIUM_RELEASE_TAG:-chromium/6462}"

echo "==> [1/8] System packages and users"
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends \
  build-essential cmake pkg-config libssl-dev curl unzip ca-certificates iptables jq python3-venv python3-pip

if ! command -v aws >/dev/null 2>&1; then
  echo "Installing AWS CLI v2..."
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
  unzip -q /tmp/awscliv2.zip -d /tmp/awscliv2-install
  sudo /tmp/awscliv2-install/aws/install
  rm -rf /tmp/awscliv2.zip /tmp/awscliv2-install
fi

sudo groupadd -f pdfx
id -u pdfx-api >/dev/null 2>&1 || sudo useradd -r -g pdfx -s /usr/sbin/nologin -d /opt/pdfx pdfx-api
id -u pdfx-worker >/dev/null 2>&1 || sudo useradd -r -g pdfx -s /usr/sbin/nologin -d /opt/pdfx pdfx-worker

sudo mkdir -p /opt/pdfx/{bin,lib,models/hf,models/rapidocr,models/cache,fixtures,worker-v2,app/services} /var/lib/pdfx/scratch
sudo touch /opt/pdfx/app/__init__.py /opt/pdfx/app/services/__init__.py

echo "==> [2/8] Install RDS global CA bundle"
sudo curl -fsSL "https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem" -o /opt/pdfx/rds-ca.pem
sudo chmod 0644 /opt/pdfx/rds-ca.pem

echo "==> [3/8] Install pinned Apache-2.0 libpdfium.so (${PDFIUM_RELEASE_TAG})"
PDFIUM_TAG_ENC="${PDFIUM_RELEASE_TAG//\//%2F}"
PDFIUM_URL="https://github.com/bblanchon/pdfium-binaries/releases/download/${PDFIUM_TAG_ENC}/pdfium-linux-x64.tgz"
mkdir -p /tmp/pdfium-extract
curl -fsSL "${PDFIUM_URL}" | tar -xz -C /tmp/pdfium-extract
sudo install -m 0755 /tmp/pdfium-extract/lib/libpdfium.so /opt/pdfx/lib/libpdfium.so
rm -rf /tmp/pdfium-extract

echo "==> [4/8] Build release Rust binaries (pdfx-api & pdfx-pdf)"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
fi
export PATH="${HOME}/.cargo/bin:${PATH}"
(
  cd "${SRC}/pdfx-rs"
  cargo build --release -p pdfx-pdf -p pdfx-api
  sudo install -m 0755 target/release/pdfx-pdf /opt/pdfx/bin/pdfx-pdf
  sudo install -m 0755 target/release/pdfx-api /opt/pdfx/bin/pdfx-api
)

echo "==> [5/8] Install worker-v2 Python venv (PyTorch CUDA + Docling 2.156 + RapidOCR)"
sudo cp -a "${SRC}/worker-v2/." /opt/pdfx/worker-v2/
sudo install -m 0644 "${SRC}/pdfx_observability.py" /opt/pdfx/pdfx_observability.py
sudo install -m 0644 "${SRC}/abc_markdown_policy.py" /opt/pdfx/app/services/abc_markdown_policy.py
sudo install -m 0644 "${SRC}/page_provenance.py" /opt/pdfx/app/services/page_provenance.py
sudo install -m 0644 "${SRC}/test-sample.pdf" /opt/pdfx/fixtures/test-sample.pdf
sudo install -m 0644 "${SRC}/test-scan.pdf" /opt/pdfx/fixtures/test-scan.pdf

sudo python3 -m venv /opt/pdfx/venv
curl -LsSf https://astral.sh/uv/install.sh | sh
UV_BIN="${HOME}/.local/bin/uv"
sudo "${UV_BIN}" pip install --python /opt/pdfx/venv/bin/python --no-cache \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch torchvision
TORCH_PIN="$(/opt/pdfx/venv/bin/python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')")"
printf '%s\n' "${TORCH_PIN}" > /tmp/pdfx-torch-constraints.txt
sudo "${UV_BIN}" pip install --python /opt/pdfx/venv/bin/python --no-cache \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match \
  -c /tmp/pdfx-torch-constraints.txt \
  -r /opt/pdfx/worker-v2/requirements.txt
rm -f /tmp/pdfx-torch-constraints.txt
rm -rf "${HOME}/.local/bin/uv" "${HOME}/.local/bin/uvx" "${HOME}/.cache/uv"

echo "==> [6/8] Pre-download & verify Docling ACCURATE + RapidOCR GPU models"
sudo env \
  HOME=/opt/pdfx \
  XDG_CACHE_HOME=/opt/pdfx/models/cache \
  HF_HOME=/opt/pdfx/models/hf \
  RAPIDOCR_HOME=/opt/pdfx/models/rapidocr \
  PDFIUM_LIB_PATH=/opt/pdfx/lib/libpdfium.so \
  /opt/pdfx/venv/bin/python - <<'PY'
import sys, tempfile
from pathlib import Path
import torch

assert torch.cuda.is_available(), "CUDA must be available during AMI GPU bake!"
print("CUDA GPU verified:", torch.cuda.get_device_name(0))

sys.path.insert(0, "/opt/pdfx/worker-v2")
from extractor import DoclingV2Engine

engine = DoclingV2Engine(
    pdfx_pdf_bin="/opt/pdfx/bin/pdfx-pdf",
    pdfium_lib_path="/opt/pdfx/lib/libpdfium.so",
    allow_cpu_dev=False,
)
engine.warmup(Path("/opt/pdfx/fixtures/test-sample.pdf"))

with tempfile.TemporaryDirectory() as td:
    res_digital = engine.extract_pdf(
        process_id="00000000-0000-0000-0000-000000000001",
        generation=1,
        input_pdf_path=Path("/opt/pdfx/fixtures/test-sample.pdf"),
        output_dir=Path(td) / "digital",
        extract_images=True,
    )
    print("Digital warmup OK:", res_digital["elapsed_ms"], "ms")

    res_scan = engine.extract_pdf(
        process_id="00000000-0000-0000-0000-000000000002",
        generation=1,
        input_pdf_path=Path("/opt/pdfx/fixtures/test-scan.pdf"),
        output_dir=Path(td) / "scan",
        extract_images=False,
    )
    print("Scan RapidOCR warmup OK:", res_scan["elapsed_ms"], "ms, is_scanned=", res_scan["is_scanned"])
PY

echo "==> [7/8] Install host scripts, sudoers, and systemd units"
sudo install -m 0755 "${SRC}/scripts/setup_nvme.sh" /opt/pdfx/bin/setup_nvme.sh
sudo install -m 0755 "${SRC}/scripts/load_ssm_env.sh" /opt/pdfx/bin/load_ssm_env.sh
sudo install -m 0755 "${SRC}/scripts/block_worker_imds.sh" /opt/pdfx/bin/block_worker_imds.sh

sudo tee /etc/sudoers.d/pdfx-api-worker-restart >/dev/null <<'EOF'
pdfx-api ALL=(root) NOPASSWD: /bin/systemctl restart pdfx-worker@8081.service, /bin/systemctl restart pdfx-worker@8082.service, /bin/systemctl restart pdfx-worker@8083.service
EOF
sudo chmod 0440 /etc/sudoers.d/pdfx-api-worker-restart
sudo visudo -cf /etc/sudoers.d/pdfx-api-worker-restart

for unit in pdfx-nvme.service pdfx-imds-block.service pdfx-env.service pdfx-worker@.service pdfx-api.service; do
  sudo install -m 0644 "${SRC}/systemd/${unit}" "/etc/systemd/system/${unit}"
done

echo "${GIT_SHA:-dev}" | sudo tee /opt/pdfx/release >/dev/null
sudo chmod 0644 /opt/pdfx/release

sudo chown -R root:pdfx /opt/pdfx
sudo chmod -R g+rX /opt/pdfx
sudo chown -R pdfx-worker:pdfx /opt/pdfx/models
sudo chown pdfx-api:pdfx /var/lib/pdfx/scratch
sudo chmod 0770 /var/lib/pdfx/scratch

sudo systemctl daemon-reload
sudo systemctl disable dlami-nvme.service 2>/dev/null || true
# Enable host prep + 3 isolated GPU worker slots at boot; UserData writes stack-specific SSM prefix overrides and enables pdfx-env + pdfx-api.
sudo systemctl enable pdfx-nvme.service pdfx-imds-block.service pdfx-worker@8081.service pdfx-worker@8082.service pdfx-worker@8083.service

echo "==> [8/8] Clean build caches to keep AMI lean"
rm -rf "${SRC}" "${HOME}/.cargo" "${HOME}/.rustup"
sudo apt-get clean
sudo rm -rf /var/lib/apt/lists/*
echo "PDFX v2 AMI provisioning complete!"
