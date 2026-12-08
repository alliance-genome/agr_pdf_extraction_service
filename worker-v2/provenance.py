"""Item-level Docling Markdown serialization and exact `merged-page-provenance-v1` sealing.

Emits the exact 13-key `pdfx-merged-page-provenance` / `merged-page-provenance-v1`
contract required by `app/services/page_provenance.py:validate_merged_page_provenance_bytes`
and `agr_ai_curation/backend/src/lib/pipeline/pdfx_page_provenance.py:parse_merged_page_provenance`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

MERGED_PAGE_PROVENANCE_SCHEMA = "pdfx-merged-page-provenance"
MERGED_PAGE_PROVENANCE_CONTRACT_VERSION = "merged-page-provenance-v1"
V2_MERGE_CONTRACT_ID = "pdfx-v2-docling-2.156-item-prov-v1"
SEG_MARKER_RE = re.compile(r'<pdfxseg id="(\d+)"/>\n?')


@dataclass(frozen=True)
class MarkedSegment:
    seg_id: int
    page_number: int | None
    text: str


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def serialize_docling_with_segments(doc: Any) -> tuple[str, list[MarkedSegment]]:
    """Serialize a DoclingDocument item-by-item, tagging each part with its 1-based page number."""
    from docling_core.transforms.serializer.markdown import (
        MarkdownDocSerializer,
        MarkdownParams,
    )

    params = MarkdownParams(
        image_placeholder="",
        escape_underscores=False,
        escape_html=False,
    )
    serializer = MarkdownDocSerializer(doc=doc, params=params)
    parts = serializer.get_parts()

    segments: list[MarkedSegment] = []
    marked_chunks: list[str] = []

    for part in parts:
        text = getattr(part, "text", None)
        if not text:
            continue

        page_no: int | None = None
        spans = getattr(part, "spans", None) or []
        for span in spans:
            item = getattr(span, "item", None)
            prov_list = getattr(item, "prov", None) or []
            if prov_list:
                raw_page = getattr(prov_list[0], "page_no", None)
                if isinstance(raw_page, int) and raw_page >= 1:
                    page_no = raw_page
                    break

        seg_id = len(segments)
        segments.append(MarkedSegment(seg_id=seg_id, page_number=page_no, text=text))
        marked_chunks.append(f'<pdfxseg id="{seg_id}"/>\n{text}')

    return "\n\n".join(marked_chunks), segments


def strip_segments_with_spans(
    marked_final_md: str,
    segments: list[MarkedSegment],
) -> tuple[str, list[tuple[int, int, int | None]]]:
    """Strip `<pdfxseg id="N"/>` sentinels and return clean Markdown + raw byte spans."""
    seg_page_map: dict[int, int | None] = {s.seg_id: s.page_number for s in segments}

    clean_parts: list[str] = []
    raw_spans: list[tuple[int, int, int | None]] = []
    byte_cursor = 0
    pos = 0
    current_page: int | None = None

    matches = list(SEG_MARKER_RE.finditer(marked_final_md))
    if not matches:
        clean_md = marked_final_md
        clean_bytes = clean_md.encode("utf-8")
        if clean_bytes:
            raw_spans.append((0, len(clean_bytes), None))
        return clean_md, raw_spans

    for idx, m in enumerate(matches):
        prefix = marked_final_md[pos : m.start()]
        if prefix:
            b = prefix.encode("utf-8")
            clean_parts.append(prefix)
            if idx == 0:
                first_id = int(m.group(1))
                raw_spans.append((byte_cursor, byte_cursor + len(b), seg_page_map.get(first_id)))
            else:
                raw_spans.append((byte_cursor, byte_cursor + len(b), current_page))
            byte_cursor += len(b)

        seg_id = int(m.group(1))
        current_page = seg_page_map.get(seg_id)
        pos = m.end()

    tail = marked_final_md[pos:]
    if tail:
        b = tail.encode("utf-8")
        clean_parts.append(tail)
        raw_spans.append((byte_cursor, byte_cursor + len(b), current_page))

    return "".join(clean_parts), raw_spans


def seal_merged_page_provenance(
    clean_md: str,
    raw_spans: list[tuple[int, int, int | None]],
    *,
    pdf_sha256: str,
    audit_sha256: str,
    source_map_sha256: dict[str, str],
    expected_page_count: int,
    merge_contract_id: str = V2_MERGE_CONTRACT_ID,
) -> tuple[dict[str, Any], bytes]:
    """Seal an exact `pdfx-merged-page-provenance` / `merged-page-provenance-v1` artifact.

    Resolves any segment lacking Docling `item.prov` deterministically (nearest known
    preceding/following page, else page 1) with `method="deterministic_fallback"` so every
    byte range has a valid 1-based `page_number` in `1..=expected_page_count`.
    """
    merged_bytes = clean_md.encode("utf-8")
    total_bytes = len(merged_bytes)
    if total_bytes < 1:
        raise ValueError("Cannot seal page provenance for empty Markdown output")

    max_seen_page = max((p for _, _, p in raw_spans if isinstance(p, int) and p >= 1), default=1)
    page_count = max(int(expected_page_count or 1), max_seen_page, 1)

    # Resolve any missing page_number deterministically using nearest neighbor (or page 1).
    resolved_spans: list[tuple[int, int, int, str]] = []
    non_empty = [(s, e, p) for s, e, p in raw_spans if e > s]
    if not non_empty:
        non_empty = [(0, total_bytes, None)]

    for idx, (start, end, raw_page) in enumerate(non_empty):
        if isinstance(raw_page, int) and 1 <= raw_page <= page_count:
            resolved_spans.append((start, end, raw_page, "direct"))
        else:
            fallback_page = _nearest_page(non_empty, idx, page_count)
            resolved_spans.append((start, end, fallback_page, "deterministic_fallback"))

    # Coalesce adjacent spans sharing (page_number, method) into strict 9-key range records.
    coalesced_raw: list[tuple[int, int, int, str]] = []
    for start, end, page_no, method in resolved_spans:
        if (
            coalesced_raw
            and coalesced_raw[-1][2] == page_no
            and coalesced_raw[-1][3] == method
            and coalesced_raw[-1][1] == start
        ):
            prev_s, _, _, _ = coalesced_raw[-1]
            coalesced_raw[-1] = (prev_s, end, page_no, method)
        else:
            coalesced_raw.append((start, end, page_no, method))

    ranges: list[dict[str, Any]] = []
    method_counts: Counter[str] = Counter()
    method_bytes: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    source_bytes: Counter[str] = Counter()

    for start, end, page_no, method in coalesced_raw:
        source = "docling"
        operation = None if method == "direct" else "nearest_page_fallback"
        slice_bytes = merged_bytes[start:end]
        evidence_digest = sha256_hex(
            _canonical_json_bytes(
                {
                    "byte_start": start,
                    "byte_end": end,
                    "page_number": page_no,
                    "method": method,
                    "source": source,
                    "slice_sha256": sha256_hex(slice_bytes),
                }
            )
        )
        range_id = sha256_hex(
            _canonical_json_bytes(
                {
                    "byte_start": start,
                    "byte_end": end,
                    "page_number": page_no,
                    "method": method,
                    "source": source,
                    "operation": operation,
                    "evidence_digest": evidence_digest,
                }
            )
        )
        ranges.append(
            {
                "byte_start": start,
                "byte_end": end,
                "page_number": page_no,
                "candidate_pages": [page_no],
                "method": method,
                "source": source,
                "operation": operation,
                "evidence_digest": evidence_digest,
                "range_id": range_id,
            }
        )
        rlen = end - start
        method_counts[method] += 1
        method_bytes[method] += rlen
        source_counts[source] += 1
        source_bytes[source] += rlen

    summary = {
        "range_counts_by_method": dict(sorted(method_counts.items())),
        "byte_counts_by_method": dict(sorted(method_bytes.items())),
        "range_counts_by_source": dict(sorted(source_counts.items())),
        "byte_counts_by_source": dict(sorted(source_bytes.items())),
    }

    core: dict[str, Any] = {
        "schema": MERGED_PAGE_PROVENANCE_SCHEMA,
        "contract_version": MERGED_PAGE_PROVENANCE_CONTRACT_VERSION,
        "pdf_sha256": pdf_sha256,
        "merged_markdown_sha256": sha256_hex(merged_bytes),
        "merged_markdown_size_bytes": total_bytes,
        "audit_sha256": audit_sha256,
        "merge_contract_id": merge_contract_id,
        "source_map_sha256": dict(sorted(source_map_sha256.items())),
        "expected_page_count": page_count,
        "ranges": ranges,
        "summary": summary,
        "llm_receipts": [],
    }
    payload = {**core, "record_sha256": sha256_hex(_canonical_json_bytes(core))}
    record_bytes = _canonical_json_bytes(payload) + b"\n"
    return payload, record_bytes


def _nearest_page(
    spans: list[tuple[int, int, int | None]],
    idx: int,
    page_count: int,
) -> int:
    for back in range(idx - 1, -1, -1):
        p = spans[back][2]
        if isinstance(p, int) and 1 <= p <= page_count:
            return p
    for fwd in range(idx + 1, len(spans)):
        p = spans[fwd][2]
        if isinstance(p, int) and 1 <= p <= page_count:
            return p
    return 1
