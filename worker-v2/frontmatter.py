"""Local small-LLM front-matter structural classifier for PDFX v2.

Architecture ("Code for Mechanics, LLM for Meaning"):
- Selects front-matter candidate blocks purely structurally via segment page provenance
  (`page <= 2`, capped at `MAX_FRONTMATTER_BLOCKS`) — zero regex/keyword cutoffs.
- Sends numbered previews (`[id] (N chars) preview`) to the co-located localhost-only
  `llama-server` running `Ministral-3-3B-Instruct-2512` (Q4_K_M, Apache-2.0) with strict
  GBNF JSON-schema output and `temperature=0.0`.
- The model NEVER authors or edits publication text; it returns only integer block IDs
  (`title_block_id`, `abstract_heading_id`, `abstract_block_ids`, `keywords_block_id`).
- Deterministic code applies ONLY structural Markdown markers:
  - Hoists `title_block_id` (carrying its `<pdfxseg>` provenance marker) to line 1 as `# `
    so `agr_abc_document_parsers.read_markdown().title` is populated while preserving every
    word of any pre-title publisher banners below it.
  - Normalizes `keywords_block_id` prefix-only to canonical `**Keywords:** ...` (preserving
    author keyword values, italics, and delimiters verbatim) before abstract boundary checks.
  - Relabels an existing short Markdown heading at `abstract_heading_id` to `## Abstract`
    (never overwriting non-heading publication text), or inserts `## Abstract` above
    `abstract_block_ids[0]` when the document has a clean structural boundary after
    `abstract_block_ids[-1]` so `read_markdown().abstract` cannot swallow unheaded body prose.
- Fails open cleanly to unmodified Docling output on any daemon error, malformed response,
  or Alliance Markdown validation regression.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any
import urllib.error
import urllib.request

from provenance import MarkedSegment, SEG_MARKER_RE

logger = logging.getLogger("pdfx.worker_v2.frontmatter")

DEFAULT_MODEL_NAME = "Ministral-3-3B-Instruct-2512"
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_FRONTMATTER_BLOCKS = 27
MAX_FRONTMATTER_PAGE = 2
MAX_PREVIEW_CHARS = 380
MAX_ABSTRACT_HEADING_CHARS = 40
MAX_KEYWORDS_CHARS = 400

SYSTEM_PROMPT = """You are a scholarly article structure classifier. You are given numbered front-matter blocks extracted from pages 1-2 of a scientific PDF (each formatted as `[id] (N chars) text`).
Identify ONLY the block IDs for:
1. `title_block_id`: the integer ID of the main article title (NOT a journal name, publisher banner, article-type label like "ARTICLE"/"RESEARCH"/"PHYSIOLOGY"/"ORIGINAL ARTICLE"/"ARTICLE OPEN", numeric/punctuation watermark like "1234567890();,:", or correspondence line), or `null` if no article title appears in the blocks. If the exact same article title appears twice (e.g., on a cover page and article header), pick the first occurrence.
2. `abstract_heading_id`: the integer ID of a standalone heading immediately preceding the main abstract (e.g., `## Abstract`, `## ABSTRACT`, `## A B S T R A C T`, `## SUMMARY`, `SUMMARY`), or `null` if the abstract has no standalone heading (including when the word "Abstract" is inline at the start of the abstract paragraph itself).
3. `abstract_block_ids`: ordered list of integer IDs of the paragraph(s) forming the main article abstract (usually 1 block, occasionally 2-4 consecutive blocks for structured abstracts with Purpose/Methods/Results/Conclusion). Return `[]` only if no main abstract appears in the blocks.
4. `keywords_block_id`: the integer ID of a standalone article keywords line (e.g. `Keywords: ...`, `KEY WORDS: ...`, `*Keywords* ...`, or a PNAS pipe-separated topic keyword bar like `microRNA | *Drosophila* | synapse plasticity` right after the abstract), or `null` if no keywords line appears. NEVER select author lists, date lines (`Received: ... | Accepted: ...`), funding lines, or subject-area headings.

Important rules:
- Do NOT include non-abstract sideboxes or editorial blurbs in `abstract_block_ids` or `abstract_heading_id`: exclude Graphical abstract, Highlights, In brief, Motivation, Author summary, eLife Assessment, Significance, Keywords, Affiliations, or Correspondence.
- For journals without an Abstract heading (e.g., Nature, Science, PNAS, Genetics/G3, Royal Society, RSC), the main abstract is typically the single summary paragraph right after the title/authors/dates (and before Keywords or Introduction paragraphs). Do NOT include Introduction body paragraphs.
- Return ONLY valid JSON matching the schema."""

RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "front_matter_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "title_block_id": {"type": ["integer", "null"]},
                "abstract_heading_id": {"type": ["integer", "null"]},
                "abstract_block_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "keywords_block_id": {"type": ["integer", "null"]},
            },
            "required": [
                "title_block_id",
                "abstract_heading_id",
                "abstract_block_ids",
                "keywords_block_id",
            ],
            "additionalProperties": False,
        },
    },
}

_BLOCK_SPLIT_RE = re.compile(r"(\n[ \t]*\n+)")
_LEADING_SEG_RE = re.compile(r'^(?:<pdfxseg\s+id="\d+"\s*/?>\n?)+')
_HEADING_PREFIX_RE = re.compile(r"^(#{1,6})[ \t]+")
_H1_PREFIX_RE = re.compile(r"^#[ \t]+")
_H2_PREFIX_RE = re.compile(r"^##[ \t]+")
_H2_ABSTRACT_RE = re.compile(r"^##[ \t]+Abstract[ \t]*$")
_LIST_OR_SPECIAL_RE = re.compile(r"^(?:[-*+][ \t]+|\d+\.[ \t]+|\||>|\[\^|---|```)")
# Exact case-sensitive match to `agr_abc_document_parsers.md_reader._KEYWORDS_RE`.
_MD_READER_KEYWORDS_RE = re.compile(r"^\*\*Keywords:\*\*[ \t]+.+$")
# Closed set of publisher keyword-label prefixes normalized strictly to `**Keywords:** `.
# Uses balanced emphasis backreference so `*Keywords:*` / `**KEYWORDS:**` strip cleanly while
# `Keywords:*Drosophila*, tau` preserves the leading italic `*` on the genus name.
_KEYWORDS_LABEL_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?P<em1>\*{1,2}|_{1,2})key[ \t]*words?"
    r"(?:[ \t]*:(?P=em1)[ \t]*|(?P=em1)(?:[ \t]*:[ \t]*|[ \t]+))"
    r"|key[ \t]*words?(?:[ \t]*:[ \t]*|[ \t]+)"
    r")",
    re.IGNORECASE,
)
_AFFIL_LINE_RE = re.compile(r"^\d+\.[ \t]+\S")


@dataclass(frozen=True)
class CandidateBlock:
    block_id: int
    chunk_idx: int
    leading_sentinels: str
    effective_seg_id: int | None
    page_number: int | None
    body: str
    preview: str
    char_count: int


def compact_preview(text: str, max_len: int = MAX_PREVIEW_CHARS) -> str:
    """Create a compact single-line preview keeping both the start and end of long blocks."""
    clean = SEG_MARKER_RE.sub("", text)
    s = re.sub(r"\s+", " ", clean).strip()
    if len(s) <= max_len:
        return s
    head = s[:260].rstrip()
    tail = s[-100:].lstrip()
    return f"{head} [...] {tail}"


def split_marked_blocks(
    marked_md: str,
    *,
    segments: list[MarkedSegment] | None = None,
) -> tuple[list[str], list[CandidateBlock]]:
    """Split sentinel-marked Markdown into reassemblable chunks and page-aware candidate blocks."""
    seg_page_map: dict[int, int | None] = (
        {s.seg_id: s.page_number for s in segments} if segments else {}
    )
    chunks = _BLOCK_SPLIT_RE.split(marked_md)
    all_blocks: list[CandidateBlock] = []
    current_seg_id: int | None = None

    for chunk_idx in range(0, len(chunks), 2):
        raw = chunks[chunk_idx]
        if not raw or not raw.strip():
            continue

        m_seg = _LEADING_SEG_RE.match(raw)
        leading_sentinels = m_seg.group(0) if m_seg else ""
        if leading_sentinels:
            seg_matches = list(SEG_MARKER_RE.finditer(leading_sentinels))
            if seg_matches:
                current_seg_id = int(seg_matches[-1].group(1))

        body = raw[len(leading_sentinels) :]
        body_seg_matches = list(SEG_MARKER_RE.finditer(body))
        block_seg_id = current_seg_id
        if body_seg_matches:
            current_seg_id = int(body_seg_matches[-1].group(1))

        if not body.strip():
            continue
        plain_body = SEG_MARKER_RE.sub("", body).strip()
        if not plain_body:
            continue

        page_no = seg_page_map.get(block_seg_id) if block_seg_id is not None else None
        all_blocks.append(
            CandidateBlock(
                block_id=len(all_blocks),
                chunk_idx=chunk_idx,
                leading_sentinels=leading_sentinels,
                effective_seg_id=block_seg_id,
                page_number=page_no,
                body=body,
                preview=compact_preview(plain_body),
                char_count=len(plain_body),
            )
        )

    return chunks, all_blocks


def select_frontmatter_window(
    all_blocks: list[CandidateBlock],
    *,
    max_blocks: int = MAX_FRONTMATTER_BLOCKS,
    max_page: int = MAX_FRONTMATTER_PAGE,
) -> list[CandidateBlock]:
    """Select page 1-2 front-matter blocks structurally (capped at `max_blocks`)."""
    window: list[CandidateBlock] = []
    for blk in all_blocks:
        if len(window) >= max_blocks:
            break
        if blk.page_number is not None and blk.page_number > max_page:
            break
        window.append(blk)
    return window


def format_window_prompt(window: list[CandidateBlock]) -> str:
    return "\n".join(
        f"[{blk.block_id}] ({blk.char_count} chars) {blk.preview}" for blk in window
    )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_classification_payload(
    parsed: Any,
    *,
    window_ids: set[int],
) -> tuple[int | None, int | None, list[int], int | None]:
    """Strictly validate the LLM JSON object and all block ID references before any edit.

    Error messages intentionally omit raw model values so publication text can never leak to logs.
    """
    if not isinstance(parsed, dict):
        raise ValueError("response_not_object")

    required = {
        "title_block_id",
        "abstract_heading_id",
        "abstract_block_ids",
        "keywords_block_id",
    }
    if set(parsed.keys()) != required:
        raise ValueError("unexpected_response_keys")

    title_id = parsed["title_block_id"]
    if title_id is not None:
        if not _is_strict_int(title_id) or title_id not in window_ids:
            raise ValueError("invalid_title_block_id")

    abs_heading_id = parsed["abstract_heading_id"]
    if abs_heading_id is not None:
        if not _is_strict_int(abs_heading_id) or abs_heading_id not in window_ids:
            raise ValueError("invalid_abstract_heading_id")

    raw_abs_ids = parsed["abstract_block_ids"]
    if not isinstance(raw_abs_ids, list):
        raise ValueError("invalid_abstract_block_ids_type")

    clean_abs_ids: list[int] = []
    seen: set[int] = set()
    for aid in raw_abs_ids:
        if not _is_strict_int(aid) or aid not in window_ids:
            raise ValueError("invalid_abstract_block_id")
        if aid not in seen:
            seen.add(aid)
            clean_abs_ids.append(aid)

    keywords_id = parsed["keywords_block_id"]
    if keywords_id is not None:
        if not _is_strict_int(keywords_id) or keywords_id not in window_ids:
            raise ValueError("invalid_keywords_block_id")

    return title_id, abs_heading_id, sorted(clean_abs_ids), keywords_id


def query_frontmatter_llm(
    window: list[CandidateBlock],
    *,
    base_url: str,
    model_name: str = DEFAULT_MODEL_NAME,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], float]:
    """Query the co-located llama-server `/v1/chat/completions` endpoint for block IDs."""
    blocks_text = format_window_prompt(window)
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Front-matter blocks:\n\n{blocks_text}\n\n"
                    "Return JSON with title_block_id, abstract_heading_id, "
                    "abstract_block_ids, and keywords_block_id."
                ),
            },
        ],
        "temperature": 0.0,
        "max_tokens": 160,
        "response_format": RESPONSE_FORMAT,
    }
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not isinstance(raw, dict):
        raise ValueError("LLM HTTP response envelope is not a JSON object")
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM HTTP response has empty or missing choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("LLM HTTP response choice[0] is not an object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("LLM HTTP response choice[0].message is missing")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM HTTP response message.content is empty or non-string")

    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Front-matter LLM returned non-object JSON payload")
    return parsed, elapsed_ms


def _is_safe_heading_target(body: str) -> bool:
    no_eol = body.rstrip("\r\n")
    stripped = no_eol.strip()
    if not stripped or "\n" in no_eol or "\r" in no_eol:
        return False
    if _LIST_OR_SPECIAL_RE.match(stripped):
        return False
    return True


def _split_chunk_sentinel(chunk: str) -> tuple[str, str]:
    m = _LEADING_SEG_RE.match(chunk)
    lead = m.group(0) if m else ""
    return lead, chunk[len(lead) :]


def _canonical_abstract_label_key(heading_text: str) -> str:
    trimmed = heading_text.strip(" \t\r\n*_:")
    tokens = trimmed.split()
    if len(tokens) >= 4 and all(len(t) == 1 and t.isascii() and t.isalpha() for t in tokens):
        return "".join(tokens).lower()
    return " ".join(tokens).lower()


def _is_safe_relabel_abstract_heading(body: str) -> bool:
    """Allow relabeling ONLY for explicit canonical abstract/summary Markdown headings.

    Prevents overwriting scientific headings like `## *Sox2* controls differentiation`.
    """
    if not _is_safe_heading_target(body):
        return False
    lead_trimmed = body.lstrip(" \t")
    if not _HEADING_PREFIX_RE.match(lead_trimmed):
        return False
    heading_text = _HEADING_PREFIX_RE.sub("", lead_trimmed, count=1).strip()
    if not (0 < len(heading_text) <= MAX_ABSTRACT_HEADING_CHARS):
        return False
    return _canonical_abstract_label_key(heading_text) in {"abstract", "summary"}


def _is_safe_abstract_body_target(body: str) -> bool:
    stripped = body.strip()
    if not stripped:
        return False
    if _HEADING_PREFIX_RE.match(stripped) or _LIST_OR_SPECIAL_RE.match(stripped):
        return False
    return True


def _split_trailing_eol(text: str) -> tuple[str, str]:
    if text.endswith("\r\n"):
        return text[:-2], "\r\n"
    if text.endswith("\n"):
        return text[:-1], "\n"
    return text, ""


def _is_keywords_heading(body: str) -> bool:
    """Return True if `body` is a standalone Markdown heading labeling a keywords section."""
    if not _is_safe_heading_target(body):
        return False
    lead_trimmed = body.lstrip(" \t")
    if not _HEADING_PREFIX_RE.match(lead_trimmed):
        return False
    heading_text = _HEADING_PREFIX_RE.sub("", lead_trimmed, count=1).strip(" \t\r\n*_:.")
    return " ".join(heading_text.split()).lower() in {"keyword", "keywords", "key word", "key words"}


def _normalize_keywords_body(body: str) -> str | None:
    """Return canonical `**Keywords:** <values>` preserving author keyword text verbatim, or None."""
    if not _is_safe_heading_target(body):
        return None
    if SEG_MARKER_RE.search(body):
        return None
    body_no_eol, eol = _split_trailing_eol(body)
    stripped = body_no_eol.strip()
    if not stripped or len(stripped) > MAX_KEYWORDS_CHARS:
        return None
    if _HEADING_PREFIX_RE.match(stripped):
        return None
    if _MD_READER_KEYWORDS_RE.match(stripped):
        return None
    # Guard against bare keyword labels with no values (e.g. `Keywords:`, `**Keywords:**`, `*Keywords:*`)
    if _KEYWORDS_LABEL_PREFIX_RE.fullmatch(f"{stripped} "):
        return None
    rest = _KEYWORDS_LABEL_PREFIX_RE.sub("", stripped, count=1).strip()
    if not rest:
        return None
    return f"**Keywords:** {rest}{eol}"


def _has_clean_abstract_end_boundary(
    ordered_blocks: list[CandidateBlock],
    chunks: list[str],
    last_abs_pos: int,
) -> bool:
    """Return True if a column-zero H2 (`## `) boundary (or EOF) terminates `last_abs_pos`.

    Matches `agr_abc_document_parsers.md_reader._heading_level`: only column-zero `## ` headings
    end `## Abstract` (indented headings, tab-separated headings, and H3s do not), and only exact
    case-sensitive `**Keywords:**` lines are stripped from `doc.abstract` into `doc.keywords`.
    """
    next_pos = last_abs_pos + 1
    if next_pos >= len(ordered_blocks):
        return True

    next_blk = ordered_blocks[next_pos]
    _, next_body = _split_chunk_sentinel(chunks[next_blk.chunk_idx])
    if next_body.startswith("## "):
        return True

    if _MD_READER_KEYWORDS_RE.match(next_body.rstrip("\r\n")):
        after_kw_pos = next_pos + 1
        if after_kw_pos >= len(ordered_blocks):
            return True
        after_kw_blk = ordered_blocks[after_kw_pos]
        _, after_kw_body = _split_chunk_sentinel(chunks[after_kw_blk.chunk_idx])
        if after_kw_body.startswith("## "):
            return True

    return False


def _ensure_sentinel(chunk: str, seg_id: int | None) -> str:
    if seg_id is None or _LEADING_SEG_RE.match(chunk):
        return chunk
    return f'<pdfxseg id="{seg_id}"/>\n{chunk}'


def apply_frontmatter_classification(
    marked_md: str,
    classification: dict[str, Any],
    *,
    segments: list[MarkedSegment] | None = None,
    max_blocks: int = MAX_FRONTMATTER_BLOCKS,
    max_page: int = MAX_FRONTMATTER_PAGE,
) -> tuple[str, dict[str, Any]]:
    """Apply block-ID structural markers (`# ` Title, `## Abstract`) preserving verbatim text.

    Raises `ValueError` if `classification` fails strict schema/ID validation so callers can
    fail open without partial edits.
    """
    chunks, all_blocks = split_marked_blocks(marked_md, segments=segments)
    window = select_frontmatter_window(all_blocks, max_blocks=max_blocks, max_page=max_page)
    window_len = len(window)
    if window_len == 0:
        return marked_md, {"applied": False, "reason": "empty_window"}

    by_id = {blk.block_id: blk for blk in window}
    title_id, abs_heading_id, abs_ids, keywords_id = validate_classification_payload(
        classification,
        window_ids=set(by_id.keys()),
    )

    modified = False
    title_action = "unchanged"
    keywords_action = "unchanged"
    abstract_action = "unchanged"
    applied_title_id: int | None = None
    applied_keywords_id: int | None = None
    applied_abs_heading_id: int | None = None
    applied_abs_ids: list[int] = []

    # Track whether the document already has an H1 and/or `## Abstract`
    hoisted_chunks: list[str] = []
    removed_chunk_indices: set[int] = set()

    # --- 1. Title H1 promotion (hoisted to line 1 so `read_markdown().title` is populated) ---
    if title_id is not None:
        title_blk = by_id[title_id]
        t_lead, cur_title_body_raw = _split_chunk_sentinel(chunks[title_blk.chunk_idx])
        cur_title_body = cur_title_body_raw.lstrip(" \t")
        title_no_eol, trailing_nl = _split_trailing_eol(cur_title_body)
        title_text = _HEADING_PREFIX_RE.sub("", title_no_eol, count=1).strip()
        plain_title_text = SEG_MARKER_RE.sub("", title_text)
        # Purely structural guard: reject empty or punctuation/digit-only watermarks (e.g. `1234567890();,:`).
        if _is_safe_heading_target(title_blk.body) and any(ch.isalpha() for ch in plain_title_text):
            applied_title_id = title_id

            # Strip leading heading markers from any heading strictly before title_block_id
            # (keeps banner text verbatim without triggering S02 or S04 before ## Abstract).
            for blk in all_blocks:
                if blk.chunk_idx >= title_blk.chunk_idx:
                    break
                b_lead, cur_body = _split_chunk_sentinel(chunks[blk.chunk_idx])
                if _HEADING_PREFIX_RE.match(cur_body.lstrip(" \t")):
                    stripped_body = _HEADING_PREFIX_RE.sub("", cur_body.lstrip(" \t"), count=1)
                    chunks[blk.chunk_idx] = f"{b_lead}{stripped_body}"
                    modified = True

            # Demote any H1 strictly after title_block_id to H2 (maintains S01).
            for blk in all_blocks:
                if blk.chunk_idx <= title_blk.chunk_idx:
                    continue
                b_lead, cur_body = _split_chunk_sentinel(chunks[blk.chunk_idx])
                if _H1_PREFIX_RE.match(cur_body.lstrip(" \t")):
                    demoted = _H1_PREFIX_RE.sub("## ", cur_body.lstrip(" \t"), count=1)
                    chunks[blk.chunk_idx] = f"{b_lead}{demoted}"
                    modified = True

            if title_blk.block_id == 0:
                new_title_chunk = f"{t_lead}# {title_text}{trailing_nl}"
                if chunks[title_blk.chunk_idx] != new_title_chunk:
                    chunks[title_blk.chunk_idx] = new_title_chunk
                    modified = True
                    title_action = "promoted_h1"
            else:
                # Hoist title block to top of document while preserving its <pdfxseg> provenance.
                # If the block immediately after the title is a non-heading, non-abstract byline
                # (e.g. author names), keep it attached right under `# Title` so pre-title banners
                # (e.g. `PHYSIOLOGY`) do not displace `doc.authors` in `read_markdown()`.
                title_sentinel = (
                    t_lead
                    if t_lead
                    else (
                        f'<pdfxseg id="{title_blk.effective_seg_id}"/>\n'
                        if title_blk.effective_seg_id is not None
                        else ""
                    )
                )
                hoisted_chunks.append(f"{title_sentinel}# {title_text}")
                removed_chunk_indices.add(title_blk.chunk_idx)

                after_title_pos = title_blk.block_id + 1
                if after_title_pos < len(all_blocks):
                    byline_blk = all_blocks[after_title_pos]
                    _, byline_body = _split_chunk_sentinel(chunks[byline_blk.chunk_idx])
                    byline_excluded = (
                        byline_blk.block_id == abs_heading_id
                        or byline_blk.block_id in abs_ids
                        or byline_blk.block_id == keywords_id
                        or _HEADING_PREFIX_RE.match(byline_body.lstrip(" \t")) is not None
                        or not _is_safe_heading_target(byline_body)
                    )
                    if not byline_excluded:
                        hoisted_byline = _ensure_sentinel(
                            chunks[byline_blk.chunk_idx], byline_blk.effective_seg_id
                        ).rstrip("\r\n")
                        hoisted_chunks.append(hoisted_byline)
                        removed_chunk_indices.add(byline_blk.chunk_idx)
                        after_title_pos += 1

                        # Keep immediately following numbered affiliation lines attached to the
                        # hoisted author byline so relocated banners do not detach affiliations.
                        while after_title_pos < len(all_blocks):
                            aff_blk = all_blocks[after_title_pos]
                            if (
                                aff_blk.block_id == abs_heading_id
                                or aff_blk.block_id in abs_ids
                                or aff_blk.block_id == keywords_id
                            ):
                                break
                            _, aff_body = _split_chunk_sentinel(chunks[aff_blk.chunk_idx])
                            aff_lines = [ln for ln in aff_body.splitlines() if ln.strip()]
                            if aff_lines and all(_AFFIL_LINE_RE.match(ln) for ln in aff_lines):
                                hoisted_aff = _ensure_sentinel(
                                    chunks[aff_blk.chunk_idx], aff_blk.effective_seg_id
                                ).rstrip("\r\n")
                                hoisted_chunks.append(hoisted_aff)
                                removed_chunk_indices.add(aff_blk.chunk_idx)
                                after_title_pos += 1
                            else:
                                break

                # Ensure first surviving block and the block immediately after the removed span
                # carry explicit <pdfxseg> sentinels so provenance does not bleed across the hoist.
                for blk in all_blocks:
                    if blk.chunk_idx not in removed_chunk_indices:
                        chunks[blk.chunk_idx] = _ensure_sentinel(
                            chunks[blk.chunk_idx], blk.effective_seg_id
                        )
                        break
                if after_title_pos < len(all_blocks):
                    nxt = all_blocks[after_title_pos]
                    chunks[nxt.chunk_idx] = _ensure_sentinel(
                        chunks[nxt.chunk_idx], nxt.effective_seg_id
                    )

                modified = True
                title_action = "hoisted_h1"

    # Build surviving block list in final document order (excluding hoisted title/byline chunks)
    surviving_blocks = [b for b in all_blocks if b.chunk_idx not in removed_chunk_indices]

    # Check if ANY surviving block already reads `## Abstract` (prevents duplicate ## Abstract)
    has_existing_abstract = any(
        _H2_ABSTRACT_RE.match(_split_chunk_sentinel(chunks[b.chunk_idx])[1].strip())
        for b in surviving_blocks
    )

    # Locate effective H1 position in final order (hoisted => H1 precedes all surviving blocks)
    effective_h1_pos: int | None = -1 if hoisted_chunks else None
    if effective_h1_pos is None:
        for pos, blk in enumerate(surviving_blocks):
            _, cur_body = _split_chunk_sentinel(chunks[blk.chunk_idx])
            if _H1_PREFIX_RE.match(cur_body.lstrip(" \t")):
                effective_h1_pos = pos
                break

    surviving_pos_by_id = {blk.block_id: pos for pos, blk in enumerate(surviving_blocks)}

    # --- 1b. Keywords prefix normalization (before Abstract so boundary check sees `**Keywords:**`) ---
    if (
        keywords_id is not None
        and keywords_id in surviving_pos_by_id
        and keywords_id != applied_title_id
        and keywords_id != abs_heading_id
        and keywords_id not in abs_ids
    ):
        kw_blk = surviving_blocks[surviving_pos_by_id[keywords_id]]
        # Skip when the original immediately preceding block was already a `## Keywords` heading
        # (e.g. Proc R Soc B `## Keywords:` followed by bare list), which avoids duplicate labeling.
        prev_was_kw_heading = (
            keywords_id > 0 and _is_keywords_heading(all_blocks[keywords_id - 1].body)
        )
        if not prev_was_kw_heading:
            kw_lead, kw_body = _split_chunk_sentinel(chunks[kw_blk.chunk_idx])
            normalized_kw = _normalize_keywords_body(kw_body)
            if normalized_kw is not None:
                chunks[kw_blk.chunk_idx] = f"{kw_lead}{normalized_kw}"
                modified = True
                applied_keywords_id = keywords_id
                keywords_action = "normalized"

    # --- 2. Abstract H2 heading normalization / non-destructive insertion ---
    if not has_existing_abstract:
        relabeled = False
        candidate_abs_ids = [
            aid
            for aid in abs_ids
            if aid != applied_title_id
            and aid != abs_heading_id
            and aid in surviving_pos_by_id
        ]

        if abs_heading_id is not None and abs_heading_id in surviving_pos_by_id:
            abs_h_pos = surviving_pos_by_id[abs_heading_id]
            abs_h_blk = surviving_blocks[abs_h_pos]
            h_lead, h_body = _split_chunk_sentinel(chunks[abs_h_blk.chunk_idx])
            after_h1 = effective_h1_pos is None or abs_h_pos > effective_h1_pos
            # Require a verified abstract body span with clean end boundary before relabeling
            # (prevents promoting `### Summary` with `abstract_block_ids=[]` into unselected prose).
            end_ok = False
            if candidate_abs_ids:
                abs_positions = sorted(surviving_pos_by_id[aid] for aid in candidate_abs_ids)
                end_ok = (
                    abs_positions[0] == abs_h_pos + 1
                    and abs_positions == list(range(abs_positions[0], abs_positions[-1] + 1))
                    and _has_clean_abstract_end_boundary(surviving_blocks, chunks, abs_positions[-1])
                )
            elif abs_heading_id in abs_ids and abs_h_pos + 1 < len(surviving_blocks):
                # Model repeated heading ID as abstract_block_ids (e.g. `H=19, A=[19]`); verify
                # the immediately following paragraph block has a clean end boundary.
                next_abs_blk = surviving_blocks[abs_h_pos + 1]
                _, next_abs_body = _split_chunk_sentinel(chunks[next_abs_blk.chunk_idx])
                end_ok = _is_safe_abstract_body_target(
                    next_abs_body
                ) and _has_clean_abstract_end_boundary(surviving_blocks, chunks, abs_h_pos + 1)
            if (
                after_h1
                and end_ok
                and abs_heading_id != applied_title_id
                and _is_safe_relabel_abstract_heading(h_body)
            ):
                trailing_nl = "\n" if h_body.endswith("\n") else ""
                chunks[abs_h_blk.chunk_idx] = f"{h_lead}## Abstract{trailing_nl}"
                modified = True
                relabeled = True
                applied_abs_heading_id = abs_heading_id
                applied_abs_ids = candidate_abs_ids
                abstract_action = "normalized_heading"

        # Non-destructive insert branch (honors empty `abstract_block_ids` — never turns a
        # rejected heading block into an abstract when the model returned `[]`!)
        if not relabeled:
            insert_ids = [
                aid
                for aid in abs_ids
                if aid != applied_title_id and aid in surviving_pos_by_id
            ]
            if insert_ids:
                abs_positions = sorted(surviving_pos_by_id[aid] for aid in insert_ids)
                is_contiguous = abs_positions == list(
                    range(abs_positions[0], abs_positions[-1] + 1)
                )
                first_pos = abs_positions[0]
                last_pos = abs_positions[-1]
                first_abs_blk = surviving_blocks[first_pos]
                a_lead, a_body = _split_chunk_sentinel(chunks[first_abs_blk.chunk_idx])
                after_h1 = effective_h1_pos is None or first_pos > effective_h1_pos
                if (
                    is_contiguous
                    and after_h1
                    and _is_safe_abstract_body_target(a_body)
                    and _has_clean_abstract_end_boundary(surviving_blocks, chunks, last_pos)
                ):
                    chunks[first_abs_blk.chunk_idx] = f"{a_lead}## Abstract\n\n{a_body}"
                    modified = True
                    applied_abs_ids = [surviving_blocks[p].block_id for p in abs_positions]
                    abstract_action = "inserted_heading"

    if not modified:
        result_md = marked_md
    else:
        rebuilt_parts: list[str] = []
        for hc in hoisted_chunks:
            rebuilt_parts.append(hc)
            rebuilt_parts.append("\n\n")

        idx = 0
        while idx < len(chunks):
            if idx in removed_chunk_indices:
                idx += 2 if idx + 1 < len(chunks) else 1
                continue
            if idx % 2 == 1 and all(
                j in removed_chunk_indices or not chunks[j].strip()
                for j in range(idx + 1, len(chunks), 2)
            ):
                idx += 1
                continue
            rebuilt_parts.append(chunks[idx])
            idx += 1

        result_md = "".join(rebuilt_parts)
        if marked_md.endswith("\n"):
            result_md = result_md.rstrip("\r\n") + "\n"

    receipt = {
        "applied": modified,
        "window_blocks": window_len,
        "title_block_id": applied_title_id,
        "keywords_block_id": applied_keywords_id,
        "abstract_heading_id": applied_abs_heading_id,
        "abstract_block_ids": applied_abs_ids,
        "title_action": title_action,
        "keywords_action": keywords_action,
        "abstract_action": abstract_action,
    }
    return result_md, receipt


def classify_and_apply_frontmatter(
    marked_md: str,
    *,
    llm_base_url: str | None,
    segments: list[MarkedSegment] | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    validate_fn: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Run local LLM front-matter classification with fail-open safety and optional validation gate."""
    if not llm_base_url or not llm_base_url.strip():
        return marked_md, {"status": "disabled"}

    _, all_blocks = split_marked_blocks(marked_md, segments=segments)
    window = select_frontmatter_window(all_blocks)
    if not window:
        return marked_md, {"status": "skipped_empty"}

    try:
        prediction, elapsed_ms = query_frontmatter_llm(
            window,
            base_url=llm_base_url,
            model_name=model_name,
            timeout_seconds=timeout_seconds,
        )
        candidate_md, receipt = apply_frontmatter_classification(
            marked_md,
            prediction,
            segments=segments,
        )
    except Exception as exc:
        # Log only fixed reason codes / exception class — never raw model text.
        reason = str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier() else type(exc).__name__
        logger.warning(
            "Front-matter local LLM fallback (%s: %s); keeping Docling headings",
            type(exc).__name__,
            reason,
        )
        err_receipt: dict[str, Any] = {
            "status": "fallback_error",
            "error_type": type(exc).__name__,
            "reason": reason,
            "model": model_name,
        }
        if isinstance(exc, urllib.error.HTTPError):
            err_receipt["http_status"] = exc.code
        return marked_md, err_receipt

    receipt.update(
        {
            "status": "applied" if receipt["applied"] else "unchanged",
            "model": model_name,
            "elapsed_ms": elapsed_ms,
        }
    )

    if receipt["applied"] and validate_fn is not None:
        try:
            reasons = validate_fn(marked_md, candidate_md)
        except Exception as exc:
            logger.warning(
                "Front-matter validation gate failed (%s); keeping original",
                type(exc).__name__,
            )
            receipt["status"] = "fallback_error"
            receipt["error_type"] = type(exc).__name__
            receipt["applied"] = False
            return marked_md, receipt
        if reasons:
            logger.warning(
                "Front-matter edit rejected by Alliance Markdown validator (%s); keeping original",
                ", ".join(reasons),
            )
            receipt["status"] = "fallback_validation"
            receipt["applied"] = False
            receipt["validation_reasons"] = list(reasons)
            return marked_md, receipt

    return candidate_md, receipt


def check_frontmatter_validation_regressions(
    baseline_clean: str,
    candidate_clean: str,
    *,
    hard_reasons_fn: Any,
    report_fn: Any,
) -> list[str]:
    """Return any hard Alliance Markdown errors or newly introduced/increased warning rule IDs."""
    from collections import Counter

    reasons = list(hard_reasons_fn(candidate_clean))
    if reasons:
        return reasons
    base_rep = report_fn(baseline_clean)
    cand_rep = report_fn(candidate_clean)
    base_counts = Counter(base_rep.get("warning_rule_ids") or [])
    cand_counts = Counter(cand_rep.get("warning_rule_ids") or [])
    new_warns = sorted(
        rule_id for rule_id, count in cand_counts.items() if count > base_counts.get(rule_id, 0)
    )
    return [f"new_warning:{w}" for w in new_warns]
