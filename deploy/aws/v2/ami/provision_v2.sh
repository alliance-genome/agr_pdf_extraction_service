#!/usr/bin/env bash
# Provision a lean, hardened PDFX v2 always-on GPU AMI (Ubuntu 24.04 DLAMI + CUDA + Rust + Docling 2.156).
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
SRC="/tmp/pdfx-src"
PDFIUM_RELEASE_TAG="${PDFIUM_RELEASE_TAG:-chromium/6462}"
LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b13101}"
LLAMA_BIN_SHA256="${LLAMA_BIN_SHA256:-1825a63a286205a20daf900ee1024354d8df1e1dc1222454c352c68aacc196d9}"
LLAMA_CUDART_SHA256="${LLAMA_CUDART_SHA256:-36907740ab07dc7826e72620d984c30b1b06a41f8d09ba53ce45b42332862d14}"
FRONTMATTER_MODEL_URL="${FRONTMATTER_MODEL_URL:-https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/7564922f37fa5bbb62b87f09a55c12f1f91d7a6a/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf}"
FRONTMATTER_MODEL_SHA256="${FRONTMATTER_MODEL_SHA256:-fd46fc371ff0509bfa8657ac956b7de8534d7d9baaa4947975c0648c3aa397f4}"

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

sudo mkdir -p /opt/pdfx/{bin,lib,llama,models/hf,models/rapidocr,models/cache,models/llm,fixtures,worker-v2,app/services} /var/lib/pdfx/scratch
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

echo "==> [5b/8] Install pinned llama.cpp (${LLAMA_CPP_TAG}, cuda-12.8) CUDA server & Apache-2.0 Ministral-3-3B-Instruct-2512 Q4_K_M"
LLAMA_BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_TAG}"
LLAMA_BIN_TGZ="/tmp/llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_TGZ="/tmp/cudart-llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
curl -fsSL --retry 3 "${LLAMA_BASE_URL}/llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o "${LLAMA_BIN_TGZ}"
echo "${LLAMA_BIN_SHA256}  ${LLAMA_BIN_TGZ}" | sha256sum -c -
curl -fsSL --retry 3 "${LLAMA_BASE_URL}/cudart-llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o "${LLAMA_CUDART_TGZ}"
echo "${LLAMA_CUDART_SHA256}  ${LLAMA_CUDART_TGZ}" | sha256sum -c -

rm -rf /tmp/llama-extract
mkdir -p /tmp/llama-extract
tar -xzf "${LLAMA_BIN_TGZ}" -C /tmp/llama-extract
tar -xzf "${LLAMA_CUDART_TGZ}" -C /tmp/llama-extract
# Flatten extracted llama-server and shared libraries (preserving .so symlinks) into /opt/pdfx/llama/
for sub in /tmp/llama-extract/*; do
  if [ -d "${sub}" ]; then
    sudo cp -a "${sub}/." /opt/pdfx/llama/
  else
    sudo cp -a "${sub}" /opt/pdfx/llama/
  fi
done
rm -rf /tmp/llama-extract "${LLAMA_BIN_TGZ}" "${LLAMA_CUDART_TGZ}"
test -x /opt/pdfx/llama/llama-server

MODEL_DEST="/opt/pdfx/models/llm/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
curl -fsSL --retry 3 "${FRONTMATTER_MODEL_URL}" -o /tmp/frontmatter-model.gguf
echo "${FRONTMATTER_MODEL_SHA256}  /tmp/frontmatter-model.gguf" | sha256sum -c -
sudo install -m 0644 /tmp/frontmatter-model.gguf "${MODEL_DEST}"
rm -f /tmp/frontmatter-model.gguf

echo "==> [6/8] Pre-download & verify Docling ACCURATE + RapidOCR + Ministral-3-3B GPU models"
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

echo "==> [6b/8] Pre-warm CUDA PTX JIT cache & smoke-test llama-server + Ministral-3-3B on GPU"
LLAMA_CUDA_CACHE="/opt/pdfx/models/cache/llama-cuda"
sudo install -d -o "$(id -u)" -g "$(id -g)" -m 0755 "${LLAMA_CUDA_CACHE}"
if command -v cuobjdump >/dev/null 2>&1; then
  echo "llama.cpp embedded CUDA architectures:"
  cuobjdump --list-elf /opt/pdfx/llama/libggml-cuda*.so 2>/dev/null | grep -oE 'sm_[0-9]+' | sort -u || true
fi

LLAMA_PID=""
cleanup_llama() {
  if [ -n "${LLAMA_PID}" ]; then
    kill "${LLAMA_PID}" 2>/dev/null || true
    wait "${LLAMA_PID}" 2>/dev/null || true
    LLAMA_PID=""
  fi
}
trap cleanup_llama EXIT

start_llama_and_wait() {
  local max_wait_s="$1"
  local log_file="$2"
  CUDA_CACHE_DISABLE=0 \
  CUDA_CACHE_PATH="${LLAMA_CUDA_CACHE}" \
  CUDA_CACHE_MAXSIZE=2147483648 \
  LD_LIBRARY_PATH=/opt/pdfx/llama /opt/pdfx/llama/llama-server \
    -m /opt/pdfx/models/llm/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
    --host 127.0.0.1 --port 8090 -ngl 99 -c 16384 -np 2 --cache-ram 256 --jinja \
    >"${log_file}" 2>&1 &
  LLAMA_PID=$!
  local i
  for i in $(seq 1 "${max_wait_s}"); do
    if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
      echo "ERROR: llama-server exited early during startup" >&2
      cat "${log_file}" >&2
      exit 1
    fi
    if curl -fsS --max-time 2 http://127.0.0.1:8090/health 2>/dev/null | grep -q '"ok"'; then
      echo "llama-server healthy in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: llama-server failed to become healthy within ${max_wait_s}s" >&2
  cat "${log_file}" >&2
  exit 1
}

# Cold start: allow up to 180s for one-time Turing sm_75 PTX JIT compilation into ${LLAMA_CUDA_CACHE}
start_llama_and_wait 180 /tmp/llama-warmup-cold.log
# Prove layers were genuinely offloaded to CUDA GPU (fail closed if llama-server fell back to CPU)
if ! nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -qE "^[[:space:]]*${LLAMA_PID},"; then
  echo "ERROR: llama-server PID ${LLAMA_PID} is NOT using CUDA GPU!" >&2
  nvidia-smi >&2
  cat /tmp/llama-warmup-cold.log >&2
  exit 1
fi
/opt/pdfx/venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "/opt/pdfx/worker-v2")
from frontmatter import classify_and_apply_frontmatter
from provenance import MarkedSegment

sample = (
    '<pdfxseg id="0"/>\n# PHYSIOLOGY\n\n'
    '<pdfxseg id="1"/>\n## Light-induced remodeling of the Drosophila phosphoproteome\n\n'
    '<pdfxseg id="2"/>\nLucas D. Kramer, Vikki M. Weake\n\n'
    '<pdfxseg id="3"/>\n## ABSTRACT\n\n'
    '<pdfxseg id="4"/>\nLight is an important environmental stimulus for vision and circadian entrainment '
    'across metazoans. Here we present a quantitative, system-wide phosphoproteomics analysis of the '
    'Drosophila visual system comparing dark-adapted and light-exposed flies across multiple time points. '
    'We identify hundreds of light-regulated phosphorylation events in phototransduction, synaptic vesicle '
    'cycling, and cytoskeletal remodeling pathways, revealing previously uncharacterized kinase substrates '
    'that dynamically coordinate retinal adaptation to changing illumination.\n\n'
    '<pdfxseg id="5"/>\nKeywords: circadian rhythm; phosphoproteomics; *Drosophila*\n\n'
    '<pdfxseg id="6"/>\n## INTRODUCTION\n'
)
segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(7)]
out, receipt = classify_and_apply_frontmatter(
    sample,
    llm_base_url="http://127.0.0.1:8090",
    segments=segs,
    timeout_seconds=180.0,
)
print("Cold front-matter LLM warmup + smoke test:", receipt)
assert receipt["status"] == "applied", receipt
assert receipt["title_block_id"] == 1, receipt
assert receipt["title_action"] == "hoisted_h1", receipt
assert receipt["keywords_block_id"] == 5, receipt
assert receipt["keywords_action"] == "normalized", receipt
assert receipt["abstract_action"] in ("normalized_heading", "inserted_heading"), receipt
assert out.startswith('<pdfxseg id="1"/>\n# Light-induced remodeling'), out[:120]
assert "## Abstract\n\n" in out
assert "**Keywords:** circadian rhythm; phosphoproteomics; *Drosophila*" in out
PY

# Verify CUDA ComputeCache was actually populated and survives restart fast!
test -n "$(find "${LLAMA_CUDA_CACHE}" -type f -print -quit)"
echo "Baked CUDA ComputeCache size: $(du -sh "${LLAMA_CUDA_CACHE}" | awk '{print $1}')"

cleanup_llama
sleep 2
echo "Verifying warm-cache restart (<20s boot, <15s inference)..."
start_llama_and_wait 20 /tmp/llama-warmup-warm.log
/opt/pdfx/venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "/opt/pdfx/worker-v2")
from frontmatter import classify_and_apply_frontmatter
from provenance import MarkedSegment

sample = (
    '<pdfxseg id="0"/>\n# iScience\n\n'
    '<pdfxseg id="1"/>\n## Metabolic regulation of stem cell differentiation in Drosophila\n\n'
    '<pdfxseg id="2"/>\nJane Doe, John Smith\n\n'
    '<pdfxseg id="3"/>\n## SUMMARY\n\n'
    '<pdfxseg id="4"/>\nCellular metabolism governs lineage decisions in adult stem cells across tissues. '
    'Using genetic perturbation and single-cell transcriptomics in Drosophila, we show that glycolytic flux '
    'in somatic niche cells is required to maintain germline stem cell self-renewal and prevent premature '
    'differentiation during aging.\n\n'
    '<pdfxseg id="5"/>\n## INTRODUCTION\n'
)
segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(6)]
out, receipt = classify_and_apply_frontmatter(
    sample,
    llm_base_url="http://127.0.0.1:8090",
    segments=segs,
    timeout_seconds=15.0,
)
print("Warm-cache restart smoke test:", receipt)
assert receipt["status"] == "applied", receipt
assert receipt["elapsed_ms"] < 15000.0, f"Warm inference too slow: {receipt['elapsed_ms']}ms"
PY

cleanup_llama
trap - EXIT
rm -f /tmp/llama-warmup-cold.log /tmp/llama-warmup-warm.log

echo "==> [7/8] Install host scripts, sudoers, and systemd units"
sudo install -m 0755 "${SRC}/scripts/setup_nvme.sh" /opt/pdfx/bin/setup_nvme.sh
sudo install -m 0755 "${SRC}/scripts/load_ssm_env.sh" /opt/pdfx/bin/load_ssm_env.sh
sudo install -m 0755 "${SRC}/scripts/block_worker_imds.sh" /opt/pdfx/bin/block_worker_imds.sh

sudo tee /etc/sudoers.d/pdfx-api-worker-restart >/dev/null <<'EOF'
pdfx-api ALL=(root) NOPASSWD: /bin/systemctl restart pdfx-worker@8081.service, /bin/systemctl restart pdfx-worker@8082.service
EOF
sudo chmod 0440 /etc/sudoers.d/pdfx-api-worker-restart
sudo visudo -cf /etc/sudoers.d/pdfx-api-worker-restart

for unit in pdfx-nvme.service pdfx-imds-block.service pdfx-env.service pdfx-frontmatter-llm.service pdfx-worker@.service pdfx-api.service; do
  sudo install -m 0644 "${SRC}/systemd/${unit}" "/etc/systemd/system/${unit}"
done

echo "${GIT_SHA:-dev}" | sudo tee /opt/pdfx/release >/dev/null
sudo chmod 0644 /opt/pdfx/release

sudo chown -R root:pdfx /opt/pdfx
sudo chmod -R g+rX /opt/pdfx
# Grant pdfx-worker write ownership ONLY to runtime model/cache dirs — keep /opt/pdfx/models/llm read-only!
sudo chown -R pdfx-worker:pdfx /opt/pdfx/models/hf /opt/pdfx/models/rapidocr /opt/pdfx/models/cache
sudo chmod 0750 /opt/pdfx/models/llm
sudo chmod 0640 /opt/pdfx/models/llm/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
sudo chown pdfx-api:pdfx /var/lib/pdfx/scratch
sudo chmod 0770 /var/lib/pdfx/scratch

sudo systemctl daemon-reload
sudo systemctl disable dlami-nvme.service 2>/dev/null || true
# Enable host prep, local front-matter LLM daemon, and 2 isolated GPU worker slots at boot;
# UserData writes stack-specific SSM prefix overrides and enables pdfx-env + pdfx-api.
sudo systemctl enable pdfx-nvme.service pdfx-imds-block.service pdfx-frontmatter-llm.service pdfx-worker@8081.service pdfx-worker@8082.service

echo "==> [8/8] Clean build caches to keep AMI lean"
rm -rf "${SRC}" "${HOME}/.cargo" "${HOME}/.rustup"
sudo apt-get clean
sudo rm -rf /var/lib/apt/lists/*
echo "PDFX v2 AMI provisioning complete!"
