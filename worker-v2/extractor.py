"""PDFX v2 Docling 2.156 GPU Extraction Engine.

Architecture:
- Zero AWS credentials, zero DB credentials, zero OpenAI calls.
- Single warm digital Docling `ACCURATE` converter kept in GPU VRAM (~0.9 GiB).
- Lazy RapidOCR converter instantiated when `pdfx-pdf prep` detects a scanned PDF
  or when digital Docling extraction produces empty Markdown (one-shot retry),
  then freed after use if host RSS exceeds `WORKER_OCR_UNLOAD_RSS_MB`.
- Deterministic Rust `pdfx-pdf` handles scan detection, landscape table auto-rotation,
  font-layer italic restoration, and safe Alliance Markdown normalization.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Reuse the canonical Alliance Markdown policy directly from the repository.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.abc_markdown_policy import (  # noqa: E402
    abc_markdown_report,
    hard_abc_validation_reasons,
)
from app.services.page_provenance import validate_merged_page_provenance_bytes  # noqa: E402
from frontmatter import (  # noqa: E402
    DEFAULT_MODEL_NAME as FRONTMATTER_DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS as FRONTMATTER_DEFAULT_TIMEOUT,
    check_frontmatter_validation_regressions,
    classify_and_apply_frontmatter,
)
from images import export_docling_pictures  # noqa: E402
from provenance import (  # noqa: E402
    SEG_MARKER_RE,
    V2_MERGE_CONTRACT_ID,
    seal_merged_page_provenance,
    serialize_docling_with_segments,
    sha256_hex,
    strip_segments_with_spans,
)

logger = logging.getLogger("pdfx.worker_v2")


class JobCancelledError(RuntimeError):
    """Raised cooperatively when pdfx-api requests job cancellation."""


class DoclingV2Engine:
    def __init__(
        self,
        *,
        pdfx_pdf_bin: str,
        pdfium_lib_path: str | None = None,
        allow_cpu_dev: bool = False,
        ocr_unload_rss_mb: float = 6500.0,
        frontmatter_llm_url: str | None = None,
        frontmatter_llm_model: str = FRONTMATTER_DEFAULT_MODEL,
        frontmatter_llm_timeout_seconds: float = FRONTMATTER_DEFAULT_TIMEOUT,
    ) -> None:
        self.pdfx_pdf_bin = pdfx_pdf_bin
        self.pdfium_lib_path = pdfium_lib_path
        self.allow_cpu_dev = allow_cpu_dev
        self.ocr_unload_rss_mb = ocr_unload_rss_mb
        self.frontmatter_llm_url = (frontmatter_llm_url or "").strip() or None
        self.frontmatter_llm_model = frontmatter_llm_model
        self.frontmatter_llm_timeout_seconds = frontmatter_llm_timeout_seconds

        self.cuda_available = False
        self.device_name: str | None = None
        self.ready = False

        self._digital_converter: Any = None
        self._digital_images_converter: Any = None
        self._ocr_converter: Any = None
        self._ocr_images_converter: Any = None
        self._lock = threading.Lock()

    def _pdfx_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.pdfium_lib_path:
            env["PDFIUM_LIB_PATH"] = self.pdfium_lib_path
        return env

    def _build_converter(self, *, do_ocr: bool, generate_picture_images: bool) -> Any:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            RapidOcrOptions,
            TableFormerMode,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        device = AcceleratorDevice.CUDA if self.cuda_available else AcceleratorDevice.CPU
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = do_ocr
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
        pipeline_options.table_structure_options.do_cell_matching = True
        pipeline_options.generate_picture_images = generate_picture_images
        pipeline_options.images_scale = 2.0 if generate_picture_images else 1.0
        pipeline_options.accelerator_options = AcceleratorOptions(
            device=device,
            num_threads=int(os.getenv("DOCLING_NUM_THREADS", "4")),
        )
        if do_ocr:
            pipeline_options.ocr_options = RapidOcrOptions(
                backend="onnxruntime",
                force_full_page_ocr=True,
            )

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def warmup(self, warmup_pdf: Path | None = None) -> None:
        """Fail-closed CUDA check + preload digital ACCURATE converter + optional 1-page warmup."""
        import torch

        self.cuda_available = bool(torch.cuda.is_available())
        if self.cuda_available:
            self.device_name = torch.cuda.get_device_name(0)
        elif not self.allow_cpu_dev:
            raise RuntimeError("CUDA is not available and PDFX_ALLOW_CPU_DEV is not enabled")
        else:
            self.device_name = "CPU (dev mode)"

        logger.info(
            "Initializing Docling 2.156 ACCURATE converter on %s (cuda=%s)",
            self.device_name,
            self.cuda_available,
        )
        t0 = time.perf_counter()
        self._digital_converter = self._build_converter(
            do_ocr=False, generate_picture_images=False
        )
        if warmup_pdf and warmup_pdf.exists():
            logger.info("Running startup warmup conversion on %s", warmup_pdf.name)
            _ = self._digital_converter.convert(str(warmup_pdf))
            if self.cuda_available:
                torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        self.ready = True
        logger.info("Docling v2 worker ready in %.2fs", elapsed)

    def _clear_secondary_converters(self, *, keep: str | None = None) -> None:
        cleared = False
        if keep != "ocr" and self._ocr_converter is not None:
            self._ocr_converter = None
            cleared = True
        if keep != "ocr_images" and self._ocr_images_converter is not None:
            self._ocr_images_converter = None
            cleared = True
        if keep != "digital_images" and self._digital_images_converter is not None:
            self._digital_images_converter = None
            cleared = True
        if cleared:
            gc.collect()
            if self.cuda_available:
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def _get_converter(self, *, is_scanned: bool, extract_images: bool) -> Any:
        if is_scanned:
            if extract_images:
                if self._ocr_images_converter is None:
                    self._clear_secondary_converters(keep="ocr_images")
                    logger.info("Lazily initializing RapidOCR+images Docling converter")
                    self._ocr_images_converter = self._build_converter(
                        do_ocr=True, generate_picture_images=True
                    )
                return self._ocr_images_converter
            if self._ocr_converter is None:
                self._clear_secondary_converters(keep="ocr")
                logger.info("Lazily initializing RapidOCR Docling converter for scanned PDF")
                self._ocr_converter = self._build_converter(
                    do_ocr=True, generate_picture_images=False
                )
            return self._ocr_converter
        if extract_images:
            if self._digital_images_converter is None:
                self._clear_secondary_converters(keep="digital_images")
                logger.info("Initializing Docling digital+images converter")
                self._digital_images_converter = self._build_converter(
                    do_ocr=False, generate_picture_images=True
                )
            return self._digital_images_converter
        return self._digital_converter

    def _maybe_release_memory(self, *, used_ocr: bool) -> None:
        current_rss = rss_mb()
        if current_rss > self.ocr_unload_rss_mb:
            logger.info(
                "Unloading lazy secondary Docling converters (RSS=%.1f MiB > %.1f MiB, used_ocr=%s)",
                current_rss,
                self.ocr_unload_rss_mb,
                used_ocr,
            )
            self._ocr_converter = None
            self._ocr_images_converter = None
            self._digital_images_converter = None
        gc.collect()
        if self.cuda_available:
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

    def extract_pdf(
        self,
        *,
        process_id: str,
        generation: int,
        input_pdf_path: Path,
        output_dir: Path,
        extract_images: bool,
        reference_curie: str | None = None,
        mod_abbreviation: str | None = None,
        source_pdf_md5: str = "",
        is_cancelled: Callable[[], bool] | None = None,
        on_stage: Callable[[str, int], None] | None = None,
    ) -> dict[str, Any]:
        """Run full v2 extraction synchronously inside the worker GPU lock."""

        def check_cancel() -> None:
            if is_cancelled and is_cancelled():
                raise JobCancelledError(f"Job {process_id} cancelled")

        def stage(name: str, pct: int) -> None:
            if on_stage:
                on_stage(name, pct)
            ndjson_events.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "process_id": process_id,
                    "generation": generation,
                    "stage": name,
                    "percent": pct,
                }
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        ndjson_events: list[dict[str, Any]] = []
        run_ndjson_path = output_dir / "run.ndjson"
        t_start = time.perf_counter()
        used_ocr = False
        ocr_fallback_on_empty_digital = False
        converter: Any = None
        ocr_converter: Any = None
        conv_res: Any = None
        doc: Any = None

        with self._lock:
            try:
                check_cancel()
                stage("pdf_prep", 10)

                # Step 1: Rust `pdfx-pdf prep` — scan detection + landscape table upright rotation
                upright_pdf = output_dir / "upright.pdf"
                prep_proc = subprocess.run(
                    [
                        self.pdfx_pdf_bin,
                        "prep",
                        str(input_pdf_path),
                        "--upright-out",
                        str(upright_pdf),
                    ],
                    env=self._pdfx_env(),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                prep_info = json.loads(prep_proc.stdout)
                is_scanned = bool(prep_info.get("is_scanned", False))
                page_count = int(prep_info.get("page_count", 0))
                rotated_entries = prep_info.get("rotated_pages") or []
                applied_rotations = {
                    int(r["page_index"]): int(r["delta_cw_deg"]) for r in rotated_entries
                }
                work_pdf = (
                    upright_pdf
                    if prep_info.get("wrote_upright_pdf") and upright_pdf.exists()
                    else input_pdf_path
                )

                check_cancel()
                stage("docling_ocr" if is_scanned else "docling_extract", 25)
                used_ocr = is_scanned

                # Step 2: Docling 2.156 ACCURATE GPU conversion
                t_doc0 = time.perf_counter()
                converter = self._get_converter(
                    is_scanned=is_scanned, extract_images=extract_images
                )
                conv_res = converter.convert(str(work_pdf))
                doc = conv_res.document
                docling_ms = (time.perf_counter() - t_doc0) * 1000.0

                check_cancel()

                # Step 3: Item-level Markdown serialization with <pdfxseg id="N"/> markers
                marked_md, segments = serialize_docling_with_segments(doc)

                # Step 3b: One-shot RapidOCR fallback when digital extraction yields empty Markdown
                # (e.g., vector-outlined supplemental figures or image-only plates that passed scan prep).
                digital_is_empty = not any(seg.text.strip() for seg in segments) and not (
                    SEG_MARKER_RE.sub("", marked_md).strip()
                )
                if not is_scanned and digital_is_empty:
                    check_cancel()
                    logger.info(
                        "Digital extraction produced empty Markdown for process_id=%s (pages=%d); "
                        "retrying once with RapidOCR",
                        process_id,
                        page_count,
                    )
                    stage("docling_ocr_fallback", 50)
                    used_ocr = True
                    ocr_fallback_on_empty_digital = True
                    # Drop digital converter/result references first so `_clear_secondary_converters()`
                    # can actually reclaim VRAM/RAM (e.g. `_digital_images_converter`) before RapidOCR loads.
                    converter = conv_res = doc = None
                    t_ocr0 = time.perf_counter()
                    ocr_converter = self._get_converter(
                        is_scanned=True, extract_images=extract_images
                    )
                    check_cancel()
                    conv_res = ocr_converter.convert(str(work_pdf))
                    doc = conv_res.document
                    docling_ms += (time.perf_counter() - t_ocr0) * 1000.0
                    check_cancel()
                    marked_md, segments = serialize_docling_with_segments(doc)

                stage("serialize_provenance", 65)
                marked_in_path = output_dir / "marked_in.md"
                marked_out_path = output_dir / "marked_out.md"
                marked_in_path.write_text(marked_md, encoding="utf-8")

                check_cancel()
                stage("italicize_normalize", 75)

                # Step 4: Deterministic Rust font-layer italicizer (digital) or Markdown hygiene (OCR)
                if not used_ocr:
                    ital_proc = subprocess.run(
                        [
                            self.pdfx_pdf_bin,
                            "italicize",
                            str(work_pdf),
                            str(marked_in_path),
                            str(marked_out_path),
                        ],
                        env=self._pdfx_env(),
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    ital_info = json.loads(ital_proc.stdout)
                else:
                    # OCR output has no PDF font-layer spans; still run soft-hyphen & heading hygiene.
                    norm_proc = subprocess.run(
                        [
                            self.pdfx_pdf_bin,
                            "normalize",
                            str(marked_in_path),
                            str(marked_out_path),
                        ],
                        env=self._pdfx_env(),
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    ital_info = {
                        "skipped": "ocr_fallback" if ocr_fallback_on_empty_digital else "scanned_pdf",
                        "normalize": json.loads(norm_proc.stdout),
                    }
                marked_final_md = marked_out_path.read_text(encoding="utf-8")

                check_cancel()
                stage("frontmatter_classify", 80)

                # Step 4b: Optional co-located small-LLM block-ID front-matter classification
                # (hoists real H1 title & ensures ## Abstract while preserving verbatim text & <pdfxseg> sentinels).
                def _validate_candidate(baseline_marked: str, candidate_marked: str) -> list[str]:
                    baseline_clean, _ = strip_segments_with_spans(baseline_marked, segments)
                    candidate_clean, _ = strip_segments_with_spans(candidate_marked, segments)
                    return check_frontmatter_validation_regressions(
                        baseline_clean,
                        candidate_clean,
                        hard_reasons_fn=hard_abc_validation_reasons,
                        report_fn=abc_markdown_report,
                    )

                marked_final_md, frontmatter_info = classify_and_apply_frontmatter(
                    marked_final_md,
                    llm_base_url=self.frontmatter_llm_url,
                    segments=segments,
                    model_name=self.frontmatter_llm_model,
                    timeout_seconds=self.frontmatter_llm_timeout_seconds,
                    validate_fn=_validate_candidate,
                )

                check_cancel()
                stage("seal_provenance", 85)

                # Step 5: Strip <pdfxseg> sentinels and validate non-empty + Alliance Markdown hard gate
                final_md, raw_spans = strip_segments_with_spans(marked_final_md, segments)
                if not final_md.strip():
                    raise RuntimeError("Extraction produced empty Markdown output")

                abc_report = abc_markdown_report(final_md)
                hard_reasons = hard_abc_validation_reasons(final_md)
                if hard_reasons:
                    raise RuntimeError(
                        f"Alliance Markdown validation failed: {', '.join(hard_reasons)}"
                    )

                docling_md_path = output_dir / "docling.md"
                merged_md_path = output_dir / "merged.md"
                page_prov_path = output_dir / "page_provenance.json"
                audit_json_path = output_dir / "audit.json"

                final_md_bytes = final_md.encode("utf-8")
                docling_md_path.write_bytes(final_md_bytes)
                merged_md_path.write_bytes(final_md_bytes)

                # Step 6: Native Docling figure export (when requested)
                exported_images: list[dict[str, Any]] = []
                if extract_images:
                    check_cancel()
                    stage("export_images", 92)
                    exported_images = export_docling_pictures(
                        doc,
                        output_dir / "images",
                        applied_rotations=applied_rotations,
                    )

                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                stage("complete", 100)

                # Step 7: Write audit.json first so its exact SHA-256 binds into merged-page-provenance-v1
                pdf_sha256 = _file_sha256(input_pdf_path)
                source_map_sha256 = {"docling": sha256_hex(final_md_bytes)}

                consensus_metrics = {
                    "mode": "docling_v2_single_extractor",
                    "engine": "docling-2.156-accurate+pdfx-pdf-rs",
                    "device": self.device_name,
                    "is_scanned": is_scanned,
                    "used_ocr": used_ocr,
                    "ocr_fallback_on_empty_digital": ocr_fallback_on_empty_digital,
                    "page_count": page_count,
                    "rotated_pages": sorted(applied_rotations.keys()),
                    "image_count": len(exported_images),
                    "docling_ms": round(docling_ms, 2),
                    "total_ms": round(elapsed_ms, 2),
                    "llm_cost_usd": 0.0,
                    "abc_markdown": abc_report,
                }

                audit_payload = {
                    "schema_version": "pdfx-audit-v2",
                    "process_id": process_id,
                    "generation": generation,
                    "reference_curie": reference_curie,
                    "mod_abbreviation": mod_abbreviation,
                    "source_pdf_md5": source_pdf_md5,
                    "pdf_sha256": pdf_sha256,
                    "prep": prep_info,
                    "italicizer": ital_info,
                    "frontmatter_classifier": frontmatter_info,
                    "metrics": consensus_metrics,
                    "rss_mb": round(rss_mb(), 1),
                }
                audit_bytes = json.dumps(
                    audit_payload, indent=2, sort_keys=True
                ).encode("utf-8")
                audit_json_path.write_bytes(audit_bytes)
                audit_sha256 = sha256_hex(audit_bytes)

                # Step 8: Seal & self-validate exact merged-page-provenance-v1 against v1/agr_ai_curation contract
                prov_record, prov_bytes = seal_merged_page_provenance(
                    final_md,
                    raw_spans,
                    pdf_sha256=pdf_sha256,
                    audit_sha256=audit_sha256,
                    source_map_sha256=source_map_sha256,
                    expected_page_count=max(page_count, 1),
                    merge_contract_id=V2_MERGE_CONTRACT_ID,
                )
                validate_merged_page_provenance_bytes(
                    prov_bytes,
                    pdf_sha256=pdf_sha256,
                    merged_sha256=sha256_hex(final_md_bytes),
                    merged_size_bytes=len(final_md_bytes),
                    audit_sha256=audit_sha256,
                    merge_contract_id=V2_MERGE_CONTRACT_ID,
                    source_map_sha256=source_map_sha256,
                )
                page_prov_path.write_bytes(prov_bytes)
                consensus_metrics["page_provenance_summary"] = prov_record["summary"]
                _write_ndjson(run_ndjson_path, ndjson_events)

                return {
                    "status": "succeeded",
                    "docling_md_path": str(docling_md_path),
                    "merged_md_path": str(merged_md_path),
                    "page_provenance_path": str(page_prov_path),
                    "audit_json_path": str(audit_json_path),
                    "run_ndjson_path": str(run_ndjson_path),
                    "images": exported_images,
                    "consensus_metrics_json": consensus_metrics,
                    "page_count": page_count,
                    "is_scanned": is_scanned,
                    "rotated_pages": sorted(applied_rotations.keys()),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            except Exception as exc:
                ndjson_events.append(
                    {
                        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "process_id": process_id,
                        "generation": generation,
                        "stage": "error",
                        "error_type": type(exc).__name__,
                    }
                )
                _write_ndjson(run_ndjson_path, ndjson_events)
                raise
            finally:
                # Release frame-local converter & document references before GC / CUDA cache flush.
                converter = ocr_converter = conv_res = doc = None
                self._maybe_release_memory(used_ocr=used_ocr)


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_ndjson(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev, separators=(",", ":")) + "\n")


def rss_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0
