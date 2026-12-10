# AGR PDF Extraction Service (PDFX v2)

PDFX converts scientific PDFs into validated Alliance Markdown with exact
page-level provenance, preserved gene/species italics, rotated-table recovery,
and figure PNG exports — running 100% self-hosted on a single always-on GPU host
with **$0.00 external LLM cost** and `/api/v1/*` extraction/download API
compatibility (retired v1 endpoints `/api/v1/config` and `/api/v1/extractions`
intentionally return `404`).

## Architecture (v2)

PDFX v2 runs co-located on an always-on `g4dn.xlarge` (NVIDIA Tesla T4, 16 GiB
VRAM, 125 GB ephemeral NVMe) behind the shared `agr-services` ALB
(`https://pdfx.alliancegenome.org`):

1. **`pdfx-api` (Rust Axum, `pdfx-rs/crates/pdfx-api`)**
   - Serves all public `/api/v1/*` routes: Cognito JWT authentication and
     pre-body `401`/`413`/`429` guards protect submission, status, cancel, and
     download routes, while `/api/v1/health*` and `/api/v1/metrics` are
     unauthenticated operational probes.
   - Streams up to 500 MiB uploads concurrently to ephemeral NVMe scratch and
     durable S3 queue storage.
   - Coordinates durable job scheduling, heartbeats, cross-instance cancellation,
     and fenced generation-scoped S3 artifact publication via shared RDS
     PostgreSQL (`pdfx_v2_job` + shared `extraction_run`, retaining read-only
     access to all historical v1 runs).
2. **`pdfx-worker@8081` & `pdfx-worker@8082` (Python FastAPI, `worker-v2/`)**
   - Two isolated localhost-only Docling 2.156 (`TableFormerMode.ACCURATE`, GPU)
     worker slots with lazy RapidOCR fallback for scanned PDFs (plus a one-shot
     RapidOCR retry when digital extraction yields empty Markdown) and native
     figure PNG export.
   - Run as unprivileged `pdfx-worker` with zero AWS/DB credentials and EC2 IMDS
     blocked via `iptables`.
3. **`pdfx-pdf` (Rust + Apache-2.0 PDFium, `pdfx-rs/crates/pdfx-pdf`)**
   - `prep`: scan detection + deterministic 90°/270° landscape table auto-rotation.
   - `italicize` / `normalize`:
     - Pre-italicization soft-hyphen cleanup (strips redundant `-\u00ad` pairs
       such as `Dcp-1` / `TurboID-based` and fuses safe typographic
       `<word>\u00ad <word>` line-wrap splits).
     - Context-anchored, superscript-aware PDF glyph-layer italic restoration
       (preserving separate adjacent gene spans like `*dpp*, *wg*` while leaving
       upright protein names un-italicized).
     - Alliance Markdown hygiene (`S01`/`S02` H1 hygiene, canonical H2 section
       headings for `Abstract`/`References`/`Acknowledgments`/back-matter plus
       collision-guarded publisher synonyms such as `Conflict of Interest`,
       `Declaration of Interests`, `Data Availability Statement`,
       `Data and Code Availability`, and `CRediT authorship contribution statement`,
       `S07` pipe-table separators, `S09` trailing newline).
4. **`pdfx-frontmatter-llm` (`llama.cpp` + `Ministral-3-3B-Instruct-2512` `Q4_K_M`, Apache-2.0)**
   - Single shared localhost-only (`127.0.0.1:8090`, `-ngl 99 -c 16384 -np 2`)
     `llama-server` daemon running under unprivileged `pdfx-worker` with IMDS
     blocked, read-only root-owned weights, pre-warmed CUDA PTX JIT cache
     (`/opt/pdfx/models/cache/llama-cuda`), zero external API calls, and >9 GiB
     VRAM headroom alongside both Docling workers.
   - **Selector, never author:** receives only structurally selected page 1–2
     front-matter block previews (via Docling segment provenance, capped at 27
     blocks) and returns strict GBNF JSON-schema block IDs (`title_block_id`,
     `abstract_heading_id`, `abstract_block_ids`, `keywords_block_id`).
   - Deterministic code applies only structural Markdown markers: hoists the
     real article title (and its immediate author byline) to line 1 as `# `
     (keeping pre-title banners verbatim below it with original page provenance
     so `read_markdown().title` and `doc.authors` are populated), normalizes
     explicit keyword lines prefix-only to canonical `**Keywords:** ...`
     (preserving author values and delimiters verbatim), relabels existing
     canonical abstract/summary headings to `## Abstract`, and inserts
     `## Abstract` above unheaded abstracts when a clean `##` or `**Keywords:**`
     boundary terminates the selection. Fails open cleanly if the daemon is
     disabled, unavailable, returns malformed output, or introduces any
     validation error or warning.
5. **Alliance Markdown & Page Provenance Sealing**
   - Every output is validated against `agr-abc-document-parsers==1.7.2`
     (`S01`–`S09`) and sealed with byte-exact `merged-page-provenance-v1`
     (`page_provenance.json`, verified against `validate_merged_page_provenance_bytes`).

### Systemd Topology on `pdfx-v2-host`

| Unit | User | Purpose |
|---|---|---|
| `pdfx-nvme.service` | `root` | Formats/mounts ephemeral NVMe at `/var/lib/pdfx/scratch` |
| `pdfx-imds-block.service` | `root` | Blocks EC2 IMDS (IPv4 + IPv6) for `pdfx-worker` UID |
| `pdfx-env.service` | `root` | Fetches allowlisted non-secret SSM params + RDS DSN (`0600`) |
| `pdfx-frontmatter-llm.service` | `pdfx-worker` | Shared local `Ministral-3-3B-Instruct-2512` `llama-server` (`127.0.0.1:8090`) |
| `pdfx-worker@8081.service`, `pdfx-worker@8082.service` | `pdfx-worker` | Two isolated Docling 2.156 GPU extraction workers |
| `pdfx-api.service` | `pdfx-api` | Public Rust HTTP API & PostgreSQL/S3 job coordinator (`:8080`) |

## REST API

Typical flow:

```bash
curl -X POST https://pdfx.alliancegenome.org/api/v1/extract \
  -H "Authorization: Bearer $PDFX_TOKEN" \
  -F "file=@paper.pdf" \
  -F "merge=true"

curl -H "Authorization: Bearer $PDFX_TOKEN" \
  https://pdfx.alliancegenome.org/api/v1/extract/PROCESS_ID

curl -H "Authorization: Bearer $PDFX_TOKEN" \
  https://pdfx.alliancegenome.org/api/v1/extract/PROCESS_ID/download/merged
```

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Shallow service + GPU worker slot health |
| `GET` | `/api/v1/health/live` | Liveness probe |
| `GET` | `/api/v1/health/deep` | Dependency (auth config, PostgreSQL, and worker slot) readiness |
| `GET` | `/api/v1/status` | Authenticated queue & idle status |
| `GET` | `/api/v1/metrics` | Service metrics |
| `POST` | `/api/v1/wake` | Compatibility wake endpoint (immediate ready on always-on v2) |
| `POST` | `/api/v1/extract` | Submit a PDF (up to 500 MiB) |
| `GET` | `/api/v1/extract/{process_id}` | Poll job status and stage progress |
| `POST` | `/api/v1/extract/{process_id}/cancel` | Cancel queued or active job |
| `GET` | `/api/v1/extract/{process_id}/download/{method}` | Download `merged`, `page_provenance`, or historical v1 outputs |
| `GET` | `/api/v1/extract/{process_id}/images` | List extracted figure images |
| `GET` | `/api/v1/extract/{process_id}/images/urls` | Presigned URLs for extracted images |
| `GET` | `/api/v1/extract/{process_id}/images/{filename}` | Download a specific figure PNG |
| `GET` | `/api/v1/extract/{process_id}/artifacts` | List durable S3 artifacts |
| `GET` | `/api/v1/extract/{process_id}/artifacts/urls` | Presigned URLs for artifacts |
| `GET` | `/api/v1/extract/{process_id}/logs` | Audit log URL (`audit.json` / `run.ndjson`) |

## Development & Validation

Run the v2 Rust, worker, and IaC test suites locally (no AWS or GPU required):

```bash
# Rust API, core, and PDFium/normalization crates
(cd pdfx-rs && cargo test)

# Python worker-v2 and CloudFormation security tests (use repo virtualenv for test_worker_v2.py)
pytest -q worker-v2/tests tests/test_aws_pdfx_v2_stack.py
# Or in a minimal Python env without legacy v1 dependencies:
python3 -m pytest -q worker-v2/tests/test_frontmatter.py tests/test_aws_pdfx_v2_stack.py

# Shell syntax and diff hygiene
bash -n deploy/aws/v2/ami/provision_v2.sh
bash -n deploy/aws/v2/scripts/load_ssm_env.sh
git diff --check
```

### Service & Worker Environment Variables (`pdfx-api` & `worker-v2/`)

| Variable | Default | Meaning |
|---|---|---|
| `MAX_CONTENT_LENGTH` | `500 MiB` | Backend upload limit |
| `PDFX_PDF_BIN` | `/usr/local/bin/pdfx-pdf` | Path to compiled `pdfx-pdf` binary |
| `PDFIUM_LIB_PATH` | unset | Path to Apache-2.0 `libpdfium.so` |
| `PDFX_ALLOW_CPU_DEV` | `false` | Allow CPU-only local dev without CUDA |
| `WORKER_OCR_UNLOAD_RSS_MB` | `6500` (`4200` in prod systemd) | RSS threshold to unload lazy RapidOCR/image converters |
| `FRONTMATTER_LLM_URL` | empty (`http://127.0.0.1:8090` in prod) | Local `llama-server` base URL; unset disables front-matter LLM |
| `FRONTMATTER_LLM_MODEL` | `Ministral-3-3B-Instruct-2512` | Model label sent in `/v1/chat/completions` & recorded in `audit.json` |
| `FRONTMATTER_LLM_TIMEOUT_SECONDS` | `15` | Per-paper timeout before fail-open to Docling headings |

## AMI Build & Zero-Downtime Deployment

1. **Bake immutable GPU AMI (`deploy/aws/v2/ami/pdfx-v2.pkr.hcl`):**
   - Compiles release `pdfx-api` and `pdfx-pdf`, installs pinned Apache-2.0
     `libpdfium.so`, PyTorch CUDA + Docling 2.156 + RapidOCR, SHA-256-verified
     `llama.cpp` (`b13101`) CUDA 12.8 binaries, and SHA-256-verified
     `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` (Apache-2.0).
   - Runs live GPU warmup smoke tests for Docling digital extraction, RapidOCR
     scanned extraction, and the `Ministral-3-3B` front-matter classifier
     (including baking and restart-verifying the CUDA PTX ComputeCache at
     `/opt/pdfx/models/cache/llama-cuda`) before snapshotting the AMI.

   ```bash
   cd deploy/aws/v2/ami
   packer init pdfx-v2.pkr.hcl
   packer build -var "git_sha=$(git rev-parse --short HEAD)" -var "subnet_id=<public-subnet-id>" pdfx-v2.pkr.hcl
   ```

2. **Roll out with zero downtime (`pdfx-v2-staging` / `pdfx-v2-asg`):**
   - Update the CloudFormation `AmiId` parameter (`UsePreviousTemplate=True`, all
     other params `UsePreviousValue=True`).
   - Run an ASG rolling Instance Refresh with `MinHealthyPercentage=100` and
     `MaxHealthyPercentage=200`. On boot, `pdfx-frontmatter-llm.service` waits
     for `llama-server` `/health` (`ExecStartPost`) before workers start, and
     ALB ELB health checks verify Docling worker readiness (`/api/v1/health`)
     before draining and terminating the prior instance (ordinary extraction
     still fails open if `llama-server` is ever unavailable).

## Security

- Never commit PDFs, credentials, tokens, private host details, account IDs,
  SSH key paths, or raw secure parameter values.
- `pdfx-v2-stack.yaml` enforces IMDSv2 (`HttpTokens: required`, hop limit 1),
  ALB-only `:8080` ingress, least-privilege IAM with explicit `Deny` on legacy
  v1 OpenAI/migration secrets, and UID-scoped `iptables` IMDS blocking on
  `pdfx-worker` (covering both Docling workers and `pdfx-frontmatter-llm`).
- Sentry reporting uses allowlisted scrubbing (`pdfx_observability.py` /
  `pdfx-core/src/sanitize.rs`) with `send_default_pii=False`.

## Legacy v1 Reference

Legacy v1 backend/proxy source (`app/`, `proxy/`, `celery_app.py`,
`deploy/aws/pdfx.md`, `docs/staged-pipeline.md`) remains in the repository for
historical reference and shared contracts (`app/services/abc_markdown_policy.py`,
`app/services/page_provenance.py`). Production traffic is served exclusively by
PDFX v2; historical v1 runs remain readable via `/api/v1/extract/{id}` and S3
audit artifacts.

## License

See [LICENSE](LICENSE).
