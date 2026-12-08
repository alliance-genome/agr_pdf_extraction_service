"""Multi-threaded concurrency and determinism tests for KANBAN-2285."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app.pipeline_errors import StageControlError
from app.services.bounded_concurrency import (
    effective_provider_concurrency,
    run_bounded_tasks,
)
from app.services.document_skeleton import (
    build_document_skeleton,
    project_native_emphasis,
)
from app.services.llm_service import (
    CandidateSelectionFailure,
    ImageTextReviewResponse,
    LLM,
    TokenAccumulator,
    _NumberedRegionDecision,
    _NumberedSelectionResponse,
)
from app.services.merge_service import BoundedCandidateSelector
from app.services.source_contracts import (
    CandidateGraph,
    CandidateStore,
    RegionCandidateGraph,
    SourceArtifact,
    SourceSpanCandidate,
)
from celery_app import _review_images_with_text_context
from config import Config
from tests.services.test_document_skeleton import _audit, _native


def _fake_llm_with_handler(handler):
    llm = LLM.__new__(LLM)
    llm.openai_timeout_seconds = 30.0
    llm.openai_max_retries = 0
    llm.usage = TokenAccumulator()
    llm.selection_call_traces = []
    llm._provider_parse = handler
    return llm


def _make_completion(parsed_obj, prompt_tokens=10, completion_tokens=5):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    message = SimpleNamespace(refusal=None, parsed=parsed_obj)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_run_bounded_tasks_enforces_cap_and_preserves_input_order(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_PROVIDER_CONCURRENCY", 3)
    assert effective_provider_concurrency(None) == 3
    assert effective_provider_concurrency(10) == 3
    assert effective_provider_concurrency(2) == 2

    started = [threading.Event() for _ in range(5)]
    release = [threading.Event() for _ in range(5)]
    lock = threading.Lock()
    active = peak = 0
    completed = []

    def worker(idx):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        started[idx].set()
        assert release[idx].wait(5)
        with lock:
            active -= 1
            completed.append(idx)
        return f"res-{idx}"

    with ThreadPoolExecutor(max_workers=1) as driver:
        fut = driver.submit(run_bounded_tasks, list(range(5)), worker, concurrency=8)
        try:
            assert all(e.wait(5) for e in started[:3])
            assert not any(e.is_set() for e in started[3:])
            for idx, nxt in ((2, 3), (1, 4)):
                release[idx].set()
                assert started[nxt].wait(5)
            for idx in (0, 3, 4):
                release[idx].set()
        finally:
            for e in release:
                e.set()
        out = fut.result(timeout=5)

    assert peak == 3
    assert active == 0
    assert completed[:2] == [2, 1]
    assert out == [f"res-{i}" for i in range(5)]


def test_run_bounded_tasks_drains_running_workers_on_stage_control_error():
    second_started = threading.Event()
    release_second = threading.Event()
    failed = threading.Event()
    drained = threading.Event()
    seen = []

    def worker(idx):
        seen.append(idx)
        if idx == 0:
            assert second_started.wait(5)
            failed.set()
            raise StageControlError("cancelled")
        second_started.set()
        assert release_second.wait(5)
        drained.set()
        return idx

    with ThreadPoolExecutor(max_workers=1) as driver:
        fut = driver.submit(run_bounded_tasks, list(range(5)), worker, concurrency=2)
        try:
            assert failed.wait(5)
            assert not fut.done()
        finally:
            release_second.set()
        with pytest.raises(StageControlError, match="cancelled"):
            fut.result(timeout=5)

    assert drained.is_set()
    assert sorted(seen) == [0, 1]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_effective_provider_concurrency_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="positive integer"):
        effective_provider_concurrency(bad)


def test_llm_bounded_id_receipt_with_trace_is_thread_safe_without_mutating_shared_traces():
    barrier = threading.Barrier(3)

    def handler(*, messages, **_kwargs):
        payload = json.loads(messages[1]["content"])
        region_id = payload["regions"][0]["region_id"]
        barrier.wait(timeout=5)
        choice = 0 if region_id == "r1" else 1
        parsed = _NumberedSelectionResponse(
            request_sha256=payload["request_sha256"],
            decisions=(_NumberedRegionDecision(region_id=region_id, choice=choice),),
        )
        return _make_completion(parsed)

    llm = _fake_llm_with_handler(handler)

    def call_one(idx):
        reason = f"r{idx}"
        return llm.resolve_bounded_id_choice_receipt_with_trace(
            reason=reason,
            baseline_id=f"none-{idx}",
            choices=[
                {"candidate_id": f"none-{idx}", "display": "none"},
                {"candidate_id": f"cand-{idx}", "display": f"cand {idx}"},
            ],
        )

    results = run_bounded_tasks([0, 1, 2], call_one, concurrency=3)
    # Worker threads must never mutate llm.selection_call_traces.
    assert llm.selection_call_traces == []
    assert len(results) == 3
    for idx, (receipt, trace) in enumerate(results):
        expected_id = f"none-{idx}" if idx == 1 else f"cand-{idx}"
        assert receipt["selected_candidate_id"] == expected_id
        assert receipt["request_sha256"] == trace["request"]["request_sha256"]
        assert trace["request"]["regions"][0]["region_id"] == f"r{idx}"


def _build_multi_batch_selection_problem(monkeypatch):
    from app.services.source_contracts import (
        CandidateSelectionBatchPlan,
        CandidateSelectionRequest,
    )

    art_g = SourceArtifact.from_text("grobid", "G alpha.\n\nG value 42.\n\nG gamma.\n")
    art_d = SourceArtifact.from_text("docling", "D alpha!\n\nD value 43.\n\nD gamma!\n")
    artifacts = {
        ("grobid", art_g.digest): art_g,
        ("docling", art_d.digest): art_d,
    }
    candidates = {}
    regions = []
    for idx, (g_txt, d_txt) in enumerate([
        ("G alpha.", "D alpha!"),
        ("G value 42.", "D value 43."),
        ("G gamma.", "D gamma!"),
    ]):
        g_start = art_g.text.index(g_txt)
        d_start = art_d.text.index(d_txt)
        g_id = f"c-g-{idx}"
        d_id = f"c-d-{idx}"
        candidates[g_id] = SourceSpanCandidate(
            candidate_id=g_id,
            occurrence_id=f"occ-{g_id}",
            structural_unit_id=f"u-{idx}",
            source="grobid",
            artifact_digest=art_g.digest,
            byte_start=g_start,
            byte_end=g_start + len(g_txt),
            candidate_type="prose",
            comparison_key=g_txt.casefold(),
        )
        candidates[d_id] = SourceSpanCandidate(
            candidate_id=d_id,
            occurrence_id=f"occ-{d_id}",
            structural_unit_id=f"u-{idx}",
            source="docling",
            artifact_digest=art_d.digest,
            byte_start=d_start,
            byte_end=d_start + len(d_txt),
            candidate_type="prose",
            comparison_key=d_txt.casefold(),
        )
        regions.append(
            RegionCandidateGraph(
                region_id=f"reg-{idx}",
                baseline_candidate_id=g_id,
                valid_paths=((g_id,), (d_id,)),
            )
        )
    store = CandidateStore(artifacts, candidates)
    graph = CandidateGraph(regions=tuple(regions))

    # Split into 1 region per batch so BoundedCandidateSelector dispatches 3 batches.
    def one_per_batch(g):
        reqs = tuple(
            CandidateSelectionRequest(regions=(store._build_selection_region_request(r),))
            for r in g.regions
        )
        return CandidateSelectionBatchPlan(requests=reqs, fallback_region_ids=())

    monkeypatch.setattr(store, "build_selection_request_batches", one_per_batch)
    return store, graph


def test_bounded_candidate_selector_runs_concurrently_with_deterministic_order_and_sol_for_numbers(monkeypatch):
    store, graph = _build_multi_batch_selection_problem(monkeypatch)
    monkeypatch.setattr(Config, "PIPELINE_PROVIDER_CONCURRENCY", 3)

    # First run serially for golden reference, then concurrently with out-of-order completion.
    def make_handler(concurrent: bool):
        started = {"reg-0": threading.Event(), "reg-1": threading.Event(), "reg-2": threading.Event()}
        release = {"reg-0": threading.Event(), "reg-1": threading.Event(), "reg-2": threading.Event()}
        lock = threading.Lock()
        active = 0
        peak = 0
        tier_by_region = {}

        def handler(*, model, messages, **_kwargs):
            nonlocal active, peak
            payload = json.loads(messages[1]["content"])
            rid = payload["regions"][0]["region_id"]
            tier = "sol" if "sol" in model else "terra"
            with lock:
                tier_by_region.setdefault(rid, []).append(tier)
                active += 1
                peak = max(peak, active)
            if concurrent and not (rid == "reg-2" and tier == "sol"):
                started[rid].set()
                assert release[rid].wait(5)
            with lock:
                active -= 1
            # Force Terra failure on reg-2 to test Terra->Sol escalation under concurrency.
            if rid == "reg-2" and tier == "terra":
                raise TimeoutError("simulated terra timeout")
            parsed = _NumberedSelectionResponse(
                request_sha256=payload["request_sha256"],
                decisions=(_NumberedRegionDecision(region_id=rid, choice=1),),
            )
            return _make_completion(parsed)

        return handler, started, release, tier_by_region, lambda: peak

    serial_handler, _, _, serial_tiers, _ = make_handler(False)
    serial_llm = _fake_llm_with_handler(serial_handler)
    serial_sel = BoundedCandidateSelector(serial_llm, concurrency=1)
    serial_res = serial_sel(store, graph)

    conc_handler, started, release, conc_tiers, get_peak = make_handler(True)
    conc_llm = _fake_llm_with_handler(conc_handler)
    conc_sel = BoundedCandidateSelector(conc_llm, concurrency=3)

    with ThreadPoolExecutor(max_workers=1) as driver:
        fut = driver.submit(conc_sel, store, graph)
        try:
            assert all(e.wait(5) for e in started.values())
            # Release in reverse order (reg-2, reg-1, reg-0).
            for rid in ("reg-2", "reg-1", "reg-0"):
                release[rid].set()
        finally:
            for e in release.values():
                e.set()
        conc_res = fut.result(timeout=5)

    assert get_peak() == 3
    # Numeric paragraph (reg-1) MUST always route straight to Sol, never Terra.
    assert conc_tiers["reg-1"] == ["sol"]
    assert conc_tiers["reg-0"] == ["terra"]
    assert conc_tiers["reg-2"] == ["terra", "sol"]
    assert conc_res == serial_res
    assert conc_sel.events == serial_sel.events
    assert [
        (t["tier"], t["outcome"], t["request"]["regions"][0]["region_id"])
        for t in conc_llm.selection_call_traces
    ] == [
        (t["tier"], t["outcome"], t["request"]["regions"][0]["region_id"])
        for t in serial_llm.selection_call_traces
    ]


def test_style_tie_breaking_runs_two_pass_concurrently_with_deterministic_replay(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_PROVIDER_CONCURRENCY", 3)
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nGene dpp.\n\nGene wg.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nGene dpp.\n\nGene dpp.\n\nGene wg.\n\nGene wg.\n\nAnchor after.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {"id": "/page/0/Text/0", "block_type": "Text", "html": "<p>Anchor before.</p>"},
                    {"id": "/page/0/Text/1", "block_type": "Text", "html": "<p>Gene <i>dpp</i>.</p>"},
                    {"id": "/page/0/Text/2", "block_type": "Text", "html": "<p>Gene <i>wg</i>.</p>"},
                    {"id": "/page/0/Text/3", "block_type": "Text", "html": "<p>Anchor after.</p>"},
                ],
            }],
        },
    )
    skeletons = {"marker": build_document_skeleton(marker, native)}
    artifacts = {"marker": marker}
    target_audit = _audit(target)

    # Serial reference via LLM.resolve_bounded_id_choice_receipt_with_trace.
    def serial_handler(*, messages, **_kwargs):
        payload = json.loads(messages[1]["content"])
        rid = payload["regions"][0]["region_id"]
        parsed = _NumberedSelectionResponse(
            request_sha256=payload["request_sha256"],
            decisions=(_NumberedRegionDecision(region_id=rid, choice=1),),
        )
        return _make_completion(parsed)

    serial_llm = _fake_llm_with_handler(serial_handler)
    serial_out = project_native_emphasis(
        target.text,
        target_audit,
        skeletons,
        artifacts,
        style_selection_resolver=serial_llm.resolve_bounded_id_choice_receipt_with_trace,
        style_selection_traces=serial_llm.selection_call_traces,
        style_selection_concurrency=1,
    )

    # Concurrent run with barrier forcing true overlap and out-of-order completion.
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = peak = 0

    def conc_handler(*, messages, **_kwargs):
        nonlocal active, peak
        payload = json.loads(messages[1]["content"])
        rid = payload["regions"][0]["region_id"]
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait(timeout=5)
        with lock:
            active -= 1
        parsed = _NumberedSelectionResponse(
            request_sha256=payload["request_sha256"],
            decisions=(_NumberedRegionDecision(region_id=rid, choice=1),),
        )
        return _make_completion(parsed)

    conc_llm = _fake_llm_with_handler(conc_handler)
    conc_out = project_native_emphasis(
        target.text,
        target_audit,
        skeletons,
        artifacts,
        style_selection_resolver=conc_llm.resolve_bounded_id_choice_receipt_with_trace,
        style_selection_traces=conc_llm.selection_call_traces,
        style_selection_concurrency=4,
    )

    assert peak == 2
    assert conc_out == serial_out
    assert "*dpp*" in conc_out[0] and "*wg*" in conc_out[0]
    assert [
        t["request"]["regions"][0]["region_id"] for t in conc_llm.selection_call_traces
    ] == [
        t["request"]["regions"][0]["region_id"] for t in serial_llm.selection_call_traces
    ]

    # Legacy direct caller passing resolve_bounded_id_choice_with_receipt without
    # style_selection_traces stays serial (never writes shared traces from workers).
    legacy_threads: list[str] = []

    def legacy_handler(*, messages, **_kwargs):
        legacy_threads.append(threading.current_thread().name)
        return serial_handler(messages=messages)

    legacy_llm = _fake_llm_with_handler(legacy_handler)
    legacy_out = project_native_emphasis(
        target.text,
        target_audit,
        skeletons,
        artifacts,
        style_selection_resolver=legacy_llm.resolve_bounded_id_choice_with_receipt,
        style_selection_concurrency=2,
    )
    assert legacy_out == serial_out
    assert all(name == threading.current_thread().name for name in legacy_threads)

    # Per-donor failure under concurrency preserves failed trace + replay parity.
    fail_second = threading.Event()
    second_reason = serial_llm.selection_call_traces[1]["request"]["regions"][0]["region_id"]

    def partial_fail_handler(*, messages, **_kwargs):
        payload = json.loads(messages[1]["content"])
        rid = payload["regions"][0]["region_id"]
        if rid == second_reason:
            try:
                raise TimeoutError("donor-2 timeout")
            finally:
                fail_second.set()
        assert fail_second.wait(5)
        return serial_handler(messages=messages)

    pf_llm = _fake_llm_with_handler(partial_fail_handler)
    pf_out = project_native_emphasis(
        target.text,
        target_audit,
        skeletons,
        artifacts,
        style_selection_resolver=pf_llm.resolve_bounded_id_choice_receipt_with_trace,
        style_selection_traces=pf_llm.selection_call_traces,
        style_selection_concurrency=2,
    )
    assert "*dpp*" in pf_out[0] and "*wg*" not in pf_out[0]
    assert [t["outcome"] for t in pf_llm.selection_call_traces] == ["valid", "terra_timeout"]


def test_token_accumulator_and_compute_cost_are_order_independent_on_tied_call_counts():
    from app.services.llm_service import compute_cost

    pricing = {
        "gpt-5.6-terra": {"input": 1.0, "cached_input": 0.1, "output": 2.0},
        "gpt-5.6-sol": {"input": 3.0, "cached_input": 0.3, "output": 6.0},
    }
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50, prompt_tokens_details=None)

    acc_a = TokenAccumulator()
    acc_a.record(usage, "source_path_selection_terra", "gpt-5.6-terra")
    acc_a.record(usage, "source_path_selection_sol", "gpt-5.6-sol")

    acc_b = TokenAccumulator()
    acc_b.record(usage, "source_path_selection_sol", "gpt-5.6-sol")
    acc_b.record(usage, "source_path_selection_terra", "gpt-5.6-terra")

    sum_a = acc_a.summary()
    sum_b = acc_b.summary()
    assert list(sum_a["breakdown"].keys()) == list(sum_b["breakdown"].keys())
    cost_a, report_a = compute_cost(sum_a, pricing)
    cost_b, report_b = compute_cost(sum_b, pricing)
    assert cost_a == cost_b
    assert report_a == report_b
    assert report_a["model_primary"] == report_b["model_primary"]


def test_review_images_with_text_context_runs_concurrently_preserves_order_and_errors(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_PROVIDER_CONCURRENCY", 3)
    images = [{"filename": f"img-{i}.png"} for i in range(5)]
    started = [threading.Event() for _ in range(5)]
    release = [threading.Event() for _ in range(5)]
    lock = threading.Lock()
    active = peak = 0

    class FakeImageLLM:
        def review_image_context(self, image):
            nonlocal active, peak
            idx = int(image["filename"].split("-")[1].split(".")[0])
            with lock:
                active += 1
                peak = max(peak, active)
            started[idx].set()
            assert release[idx].wait(5)
            with lock:
                active -= 1
            if idx == 2:
                raise RuntimeError("transient error on img-2")
            return ImageTextReviewResponse(
                classification="scientific_figure",
                is_scientific_figure=True,
                confidence=0.95,
                figure_label=f"Figure {idx + 1}",
                figure_number=str(idx + 1),
            )

    with ThreadPoolExecutor(max_workers=1) as driver:
        fut = driver.submit(
            _review_images_with_text_context, images, FakeImageLLM(), concurrency=8
        )
        try:
            assert all(e.wait(5) for e in started[:3])
            assert not any(e.is_set() for e in started[3:])
            for idx, nxt in ((2, 3), (1, 4)):
                release[idx].set()
                assert started[nxt].wait(5)
            for idx in (0, 3, 4):
                release[idx].set()
        finally:
            for e in release:
                e.set()
        reviewed = fut.result(timeout=5)

    assert peak == 3
    assert [img["filename"] for img in reviewed] == [f"img-{i}.png" for i in range(5)]
    assert reviewed[2]["image_reviewed"] is False
    assert "RuntimeError" in reviewed[2]["image_review_error"]
    for idx in (0, 1, 3, 4):
        assert reviewed[idx]["image_reviewed"] is True
        assert reviewed[idx]["figure_label"] == f"Figure {idx + 1}"


def test_review_images_with_text_context_drains_on_stage_control_error():
    images = [{"filename": f"img-{i}.png"} for i in range(4)]
    second_started = threading.Event()
    release_second = threading.Event()
    drained = threading.Event()

    class CancellingLLM:
        def review_image_context(self, image):
            if image["filename"] == "img-0.png":
                assert second_started.wait(5)
                raise StageControlError("deadline")
            second_started.set()
            assert release_second.wait(5)
            drained.set()
            return ImageTextReviewResponse(
                classification="scientific_figure",
                is_scientific_figure=True,
                confidence=0.9,
            )

    with ThreadPoolExecutor(max_workers=1) as driver:
        fut = driver.submit(
            _review_images_with_text_context, images, CancellingLLM(), concurrency=2
        )
        try:
            assert second_started.wait(5)
        finally:
            release_second.set()
        with pytest.raises(StageControlError, match="deadline"):
            fut.result(timeout=5)
    assert drained.is_set()
