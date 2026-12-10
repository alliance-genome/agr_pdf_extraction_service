"""Localhost-only FastAPI daemon for PDFX v2 Docling GPU extraction.

Bound strictly to 127.0.0.1:8081; invoked only by co-located `pdfx-api`.
Runs as unprivileged `pdfx-worker` user with zero AWS/DB credentials and IMDS blocked.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from extractor import DoclingV2Engine, JobCancelledError, rss_mb  # noqa: E402
import pdfx_observability  # noqa: E402

logging.basicConfig(
    level=os.getenv("PDFX_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("pdfx.worker_v2.main")


class ExtractRequest(BaseModel):
    process_id: str
    generation: int
    input_pdf_path: str
    output_dir: str
    extract_images: bool = False
    reference_curie: str | None = None
    mod_abbreviation: str | None = None
    source_pdf_md5: str = ""
    requested_methods: list[str] = ["docling"]
    merge: bool = True


class WorkerState:
    def __init__(self, engine: DoclingV2Engine) -> None:
        self.engine = engine
        self.state_lock = threading.Lock()
        self.active_process_id: str | None = None
        self.active_stage: str | None = None
        self.progress_percent: int | None = None
        self.cancel_events: dict[str, threading.Event] = {}


def create_app(engine: DoclingV2Engine | None = None, *, skip_warmup: bool = False) -> FastAPI:
    if engine is None:
        pdfx_pdf_bin = os.getenv("PDFX_PDF_BIN", "/usr/local/bin/pdfx-pdf")
        pdfium_lib = os.getenv("PDFIUM_LIB_PATH")
        allow_cpu = os.getenv("PDFX_ALLOW_CPU_DEV", "false").lower() in {"1", "true", "yes"}
        ocr_unload_rss_mb = float(os.getenv("WORKER_OCR_UNLOAD_RSS_MB", "6500"))
        frontmatter_llm_url = os.getenv("FRONTMATTER_LLM_URL", "").strip() or None
        frontmatter_llm_model = os.getenv(
            "FRONTMATTER_LLM_MODEL", "Ministral-3-3B-Instruct-2512"
        ).strip()
        frontmatter_llm_timeout = float(os.getenv("FRONTMATTER_LLM_TIMEOUT_SECONDS", "15"))
        engine = DoclingV2Engine(
            pdfx_pdf_bin=pdfx_pdf_bin,
            pdfium_lib_path=pdfium_lib,
            allow_cpu_dev=allow_cpu,
            ocr_unload_rss_mb=ocr_unload_rss_mb,
            frontmatter_llm_url=frontmatter_llm_url,
            frontmatter_llm_model=frontmatter_llm_model,
            frontmatter_llm_timeout_seconds=frontmatter_llm_timeout,
        )

    state = WorkerState(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Worker has zero AWS credentials; only initialize Sentry if an explicit DSN is provided.
        if os.getenv("SENTRY_DSN", "").strip():
            try:
                import sentry_sdk
                from sentry_sdk.integrations.dedupe import DedupeIntegration
                from sentry_sdk.integrations.excepthook import ExcepthookIntegration
                from sentry_sdk.integrations.threading import ThreadingIntegration

                sentry_sdk.init(
                    dsn=os.getenv("SENTRY_DSN", "").strip(),
                    environment=os.getenv("SENTRY_ENVIRONMENT", "local"),
                    release=os.getenv("SENTRY_RELEASE", "pdfx@2.0"),
                    server_name="pdfx",
                    default_integrations=False,
                    auto_enabling_integrations=False,
                    integrations=[DedupeIntegration(), ExcepthookIntegration(), ThreadingIntegration()],
                    send_default_pii=False,
                    include_local_variables=False,
                    include_source_context=False,
                    max_breadcrumbs=0,
                    traces_sample_rate=0.0,
                    before_send=pdfx_observability.sanitize_event,
                    before_send_transaction=pdfx_observability.sanitize_event,
                )
                sentry_sdk.set_tag("pdfx.component", "worker")
            except Exception:
                logger.warning("Sentry initialization failed for worker-v2; continuing without Sentry")

        if not skip_warmup:
            warmup_pdf_env = os.getenv("PDFX_WARMUP_PDF")
            warmup_pdf = Path(warmup_pdf_env) if warmup_pdf_env else None
            await asyncio.to_thread(engine.warmup, warmup_pdf)
        yield

    app = FastAPI(title="PDFX v2 Internal Worker", lifespan=lifespan)
    app.state.worker_state = state

    @app.get("/internal/health")
    async def internal_health() -> dict[str, Any]:
        with state.state_lock:
            active_id = state.active_process_id
            active_stage = state.active_stage
            pct = state.progress_percent

        ready = bool(state.engine.ready)
        cuda = bool(state.engine.cuda_available)
        return {
            "status": "ok" if ready else "warming_up",
            "ready": ready,
            "busy": active_id is not None,
            "cuda_available": cuda,
            "device_name": state.engine.device_name,
            "active_process_id": active_id,
            "active_stage": active_stage,
            "progress_percent": pct,
            "rss_mb": round(rss_mb(), 1),
        }

    @app.post("/internal/cancel/{process_id}")
    async def internal_cancel(process_id: str) -> dict[str, Any]:
        signalled = False
        with state.state_lock:
            if state.active_process_id == process_id:
                ev = state.cancel_events.get(process_id)
                if ev is not None:
                    ev.set()
                    signalled = True
        if signalled:
            logger.info("Cancellation flag set for active process_id=%s", process_id)
        return {"process_id": process_id, "cancel_signalled": signalled}

    @app.post("/internal/extract")
    async def internal_extract(req: ExtractRequest) -> dict[str, Any]:
        if not state.engine.ready:
            raise HTTPException(status_code=503, detail="Worker not ready yet")

        with state.state_lock:
            if state.active_process_id is not None:
                raise HTTPException(status_code=409, detail="Worker already busy")
            state.active_process_id = req.process_id
            state.active_stage = "starting"
            state.progress_percent = 5
            cancel_ev = state.cancel_events.setdefault(req.process_id, threading.Event())

        def on_stage(stage_name: str, pct: int) -> None:
            with state.state_lock:
                state.active_stage = stage_name
                state.progress_percent = pct

        try:
            result = await asyncio.to_thread(
                state.engine.extract_pdf,
                process_id=req.process_id,
                generation=req.generation,
                input_pdf_path=Path(req.input_pdf_path),
                output_dir=Path(req.output_dir),
                extract_images=req.extract_images,
                reference_curie=req.reference_curie,
                mod_abbreviation=req.mod_abbreviation,
                source_pdf_md5=req.source_pdf_md5,
                is_cancelled=cancel_ev.is_set,
                on_stage=on_stage,
            )
            return result
        except JobCancelledError:
            raise HTTPException(status_code=499, detail="Job cancelled")
        except Exception as exc:
            logger.exception("Extraction failed for process_id=%s", req.process_id)
            pdfx_observability.capture_failure(
                exc,
                process_id=req.process_id,
                stage="extraction",
                generation=req.generation,
            )
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
        finally:
            with state.state_lock:
                state.active_process_id = None
                state.active_stage = None
                state.progress_percent = None
                state.cancel_events.pop(req.process_id, None)

    return app


app = create_app() if os.getenv("PDFX_WORKER_NO_AUTO_APP", "false").lower() != "true" else None


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("WORKER_BIND_HOST", "127.0.0.1")
    port = int(os.getenv("WORKER_BIND_PORT", "8081"))
    uvicorn.run(
        app if app is not None else create_app(),
        host=host,
        port=port,
        log_level=os.getenv("PDFX_LOG_LEVEL", "info").lower(),
        workers=1,
    )
