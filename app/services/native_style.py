"""Compact, positive-only native PDF italic evidence for GROBID and Docling."""

from __future__ import annotations

import json
import io
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


NATIVE_STYLE_SCHEMA = "pdfx-native-style"
NATIVE_STYLE_CONTRACT_VERSION = "native-style-v1"
NATIVE_STYLE_MEDIA_TYPE = "application/vnd.alliance.pdfx-native-style+json"
_CAMEL_BOUNDARY_1 = re.compile(r"([a-z])([A-Z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_FONT_STYLE_TOKEN = re.compile(r"[a-z]+")
_DELIMITED_ITALIC_SUFFIX = re.compile(r"\.(?:bi|i)(?:$|\+)", re.IGNORECASE)
_EXPLICIT_ITALIC_TOKENS = frozenset(
    {"it", "ita", "ital", "italic", "italics", "oblique", "kursiv"}
)


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def unavailable_native_style_bytes(source: str, reason: str) -> bytes:
    """Return a valid sidecar that makes no typography claim."""

    return _json_bytes(
        {
            "schema": NATIVE_STYLE_SCHEMA,
            "contract_version": NATIVE_STYLE_CONTRACT_VERSION,
            "source": source,
            "status": "unavailable",
            "reason": reason,
            "pages": [],
        }
    )


_STYLE_SEGMENT_DELIMITER = re.compile(r"[-,_]")
_OLD_ITALIC_SCRIPT_RE = re.compile(r"\bold\s+italic\b", re.IGNORECASE)


def font_name_is_explicit_italic(font_name: str) -> bool:
    """Recognize explicit PostScript-style italic/oblique name components.

    When a PostScript style delimiter (``-``, ``,``, or ``_``) is present, only
    the style component(s) after the family name are inspected so script names
    like ``NotoSansOldItalic-Regular`` are not misclassified. Splits CamelCase
    boundaries for compound styles (e.g. ``BoldItalic``, ``SemiBoldIt``,
    ``BoldOblique``), excludes the ``Old Italic`` script family name (both
    spaced and CamelCase), and recognizes delimited publisher ``.I`` / ``.BI``
    suffixes (e.g. ``AdvOTce3d9a73.I``).
    """

    name = font_name.strip().lstrip("/")
    if not name:
        return False
    if "+" in name:
        prefix, remainder = name.split("+", 1)
        if len(prefix) == 6 and prefix.isalpha():
            name = remainder
    if _DELIMITED_ITALIC_SUFFIX.search(name):
        return True
    if _STYLE_SEGMENT_DELIMITER.search(name):
        family_part, style_part = _STYLE_SEGMENT_DELIMITER.split(name, 1)
        style_split = _CAMEL_BOUNDARY_2.sub(r"\1 \2", style_part)
        style_split = _CAMEL_BOUNDARY_1.sub(r"\1 \2", style_split)
        style_split = _OLD_ITALIC_SCRIPT_RE.sub(" ", style_split)
        style_tokens = _FONT_STYLE_TOKEN.findall(style_split.casefold())
        if any(
            token in _EXPLICIT_ITALIC_TOKENS
            or "italic" in token
            or "oblique" in token
            for token in style_tokens
        ):
            return True
        family_split = _CAMEL_BOUNDARY_2.sub(r"\1 \2", family_part)
        family_split = _CAMEL_BOUNDARY_1.sub(r"\1 \2", family_split)
        family_split = _OLD_ITALIC_SCRIPT_RE.sub(" ", family_split)
        family_tokens = _FONT_STYLE_TOKEN.findall(family_split.casefold())
        return any(
            "italic" in token or "oblique" in token
            for token in family_tokens
        )
    split_name = _CAMEL_BOUNDARY_2.sub(r"\1 \2", name)
    split_name = _CAMEL_BOUNDARY_1.sub(r"\1 \2", split_name)
    split_name = _OLD_ITALIC_SCRIPT_RE.sub(" ", split_name)
    tokens = _FONT_STYLE_TOKEN.findall(split_name.casefold())
    return any(
        token in _EXPLICIT_ITALIC_TOKENS
        or "italic" in token
        or "oblique" in token
        for token in tokens
    )


@dataclass(frozen=True)
class _Cell:
    text: str
    italic: bool
    style: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)


def _same_line(previous: _Cell, current: _Cell) -> bool:
    previous_center = (previous.top + previous.bottom) / 2
    current_center = (current.top + current.bottom) / 2
    tolerance = max(previous.height, current.height) * 0.55
    return abs(previous_center - current_center) <= tolerance


def _cell_separator(previous: _Cell, current: _Cell) -> str:
    if not previous.text or not current.text:
        return ""
    if previous.text[-1].isspace() or current.text[0].isspace():
        return ""
    average_height = max((previous.height + current.height) / 2, 1.0)
    return "" if current.left - previous.right <= average_height * 0.12 else " "


_SPAN_SEPARATING_PUNCTUATION = (",", ";")
_SPAN_EDGE_TRIM_CHARS = ",;/ \t"


def _is_wholly_enclosed(segment: str, open_br: str, close_br: str) -> bool:
    if len(segment) < 2 or segment[0] != open_br or segment[-1] != close_br:
        return False
    depth = 0
    for idx, ch in enumerate(segment):
        if ch == open_br:
            depth += 1
        elif ch == close_br:
            depth -= 1
            if depth == 0:
                return idx == len(segment) - 1
    return False


def _split_and_trim_italic_span(
    text: str,
    start: int,
    end: int,
    styles: list[str],
) -> list[dict]:
    """Split italic spans across comma/semicolon/alnum-slash separators and trim unmatched brackets."""

    def trim_bounds(s: int, e: int) -> tuple[int, int]:
        changed = True
        while changed and s < e:
            changed = False
            while s < e and text[s] in _SPAN_EDGE_TRIM_CHARS:
                s += 1
                changed = True
            while e > s and text[e - 1] in _SPAN_EDGE_TRIM_CHARS:
                e -= 1
                changed = True
            if s >= e:
                break
            segment = text[s:e]
            # Trim unmatched or wholly enclosing outer brackets while keeping
            # balanced Drosophila symbols like E(spl), Su(H), Df(2L), w[1118].
            for open_br, close_br in (("(", ")"), ("[", "]")):
                if s < e and text[s] == close_br:
                    s += 1
                    changed = True
                    break
                if s < e and text[e - 1] == open_br:
                    e -= 1
                    changed = True
                    break
                open_cnt = segment.count(open_br)
                close_cnt = segment.count(close_br)
                if s < e and text[s] == open_br and open_cnt > close_cnt:
                    s += 1
                    changed = True
                    break
                if s < e and text[e - 1] == close_br and close_cnt > open_cnt:
                    e -= 1
                    changed = True
                    break
                if _is_wholly_enclosed(segment, open_br, close_br):
                    s += 1
                    e -= 1
                    changed = True
                    break
        return s, e

    # Step 1: split at commas and semicolons first so unrelated list items
    # (e.g. "(GstE7,+/−,AOX2)") never influence local slash classification.
    list_cuts = [start]
    for idx in range(start, end):
        if text[idx] in (",", ";"):
            list_cuts.append(idx)
            list_cuts.append(idx + 1)
    list_cuts.append(end)

    # Step 2: within each list segment, split on "/" only when local operands
    # on both sides contain alphanumeric characters (keeping "+/−" intact).
    final_segments: list[tuple[int, int]] = []
    for seg_start, seg_end in zip(list_cuts[0::2], list_cuts[1::2]):
        slash_cuts = [seg_start]
        for idx in range(seg_start, seg_end):
            if text[idx] == "/":
                left_has_alnum = any(c.isalnum() for c in text[seg_start:idx])
                right_has_alnum = any(c.isalnum() for c in text[idx + 1 : seg_end])
                if left_has_alnum and right_has_alnum:
                    slash_cuts.append(idx)
                    slash_cuts.append(idx + 1)
        slash_cuts.append(seg_end)
        for sub_start, sub_end in zip(slash_cuts[0::2], slash_cuts[1::2]):
            final_segments.append((sub_start, sub_end))

    out: list[dict] = []
    for seg_start, seg_end in final_segments:
        s, e = trim_bounds(seg_start, seg_end)
        if e > s and any(not ch.isspace() for ch in text[s:e]):
            out.append({"start": s, "end": e, "styles": styles})
    return out


def _line_record(
    *,
    native_id: str,
    cells: Iterable[_Cell],
) -> dict | None:
    cells = tuple(cell for cell in cells if cell.text)
    if not cells:
        return None
    parts: list[str] = []
    spans: list[dict] = []
    active_start: int | None = None
    active_styles: list[str] = []

    def length() -> int:
        return sum(len(part) for part in parts)

    def flush_active() -> None:
        nonlocal active_start, active_styles
        if active_start is not None:
            spans.append(
                {
                    "start": active_start,
                    "end": length(),
                    "styles": sorted(set(active_styles)),
                }
            )
            active_start = None
            active_styles = []

    for index, cell in enumerate(cells):
        prev_breaks_list = (
            index > 0
            and cells[index - 1].text.rstrip().endswith(_SPAN_SEPARATING_PUNCTUATION)
        )
        next_breaks_list = (
            index + 1 < len(cells)
            and cells[index + 1].text.lstrip().startswith(_SPAN_SEPARATING_PUNCTUATION)
        )
        cell_is_italic = cell.italic or (
            cell.text.isspace()
            and index > 0
            and index + 1 < len(cells)
            and cells[index - 1].italic
            and cells[index + 1].italic
            and not prev_breaks_list
            and not next_breaks_list
        )
        if not cell_is_italic:
            flush_active()
        elif (
            active_start is not None
            and index > 0
            and not cell.text.isspace()
            and (
                prev_breaks_list
                or cell.text.lstrip().startswith(_SPAN_SEPARATING_PUNCTUATION)
            )
        ):
            flush_active()
        if index:
            separator = _cell_separator(cells[index - 1], cell)
            parts.append(separator)
        if cell_is_italic and active_start is None:
            active_start = length()
            active_styles = []
        parts.append(cell.text)
        if cell_is_italic and cell.style:
            active_styles.append(cell.style)
    flush_active()
    text = "".join(parts)
    trimmed_spans: list[dict] = []
    for span in spans:
        trimmed_spans.extend(
            _split_and_trim_italic_span(
                text, span["start"], span["end"], span["styles"]
            )
        )
    return {
        "native_id": native_id,
        "text": text,
        "italic_spans": trimmed_spans,
    }


def docling_native_style_bytes(conversion_result) -> bytes:
    """Serialize materialized, font-preserving Docling PDF word cells."""

    pages = []
    for page_index, page in enumerate(conversion_result.pages, 1):
        parsed_page = getattr(page, "parsed_page", None)
        # Docling 2.113 computes character cells for layout work but does not
        # materialize them in the retained SegmentedPdfPage. Word cells are the
        # smallest retained PDF cells that carry font names; OCR TextCells have
        # no font_name and therefore make no typography claim below.
        raw_cells = () if parsed_page is None else parsed_page.word_cells
        cells: list[_Cell] = []
        for raw_cell in raw_cells:
            font_name = getattr(raw_cell, "font_name", None)
            if not isinstance(font_name, str) or not font_name.strip():
                continue
            text = getattr(raw_cell, "text", None)
            rect = getattr(raw_cell, "rect", None)
            if not isinstance(text, str) or not text or rect is None:
                continue
            bbox = rect.to_bounding_box()
            vertical_start = min(float(bbox.t), float(bbox.b))
            vertical_end = max(float(bbox.t), float(bbox.b))
            cells.append(
                _Cell(
                    text=text,
                    italic=font_name_is_explicit_italic(font_name),
                    style=font_name,
                    left=float(bbox.l),
                    top=vertical_start,
                    right=float(bbox.r),
                    bottom=vertical_end,
                )
            )
        grouped: list[list[_Cell]] = []
        for cell in cells:
            if grouped and _same_line(grouped[-1][-1], cell):
                grouped[-1].append(cell)
            else:
                grouped.append([cell])
        lines = [
            record
            for line_index, group in enumerate(grouped)
            if (
                record := _line_record(
                    native_id=f"docling-page-{page_index}-line-{line_index}",
                    cells=group,
                )
            )
            is not None
        ]
        pages.append({"page_no": page_index, "lines": lines})
    return _json_bytes(
        {
            "schema": NATIVE_STYLE_SCHEMA,
            "contract_version": NATIVE_STYLE_CONTRACT_VERSION,
            "source": "docling",
            "status": "available",
            "pages": pages,
        }
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _alto_native_style_source(source) -> bytes:
    styles: dict[str, tuple[bool, str]] = {}
    pages = []
    current_page_no = None
    current_lines = None
    for event, node in ET.iterparse(source, events=("start", "end")):
        local = _local_name(node.tag)
        if event == "start" and local == "Page":
            page_index = len(pages) + 1
            try:
                current_page_no = int(
                    node.attrib.get("PHYSICAL_IMG_NR", page_index)
                )
            except ValueError:
                current_page_no = page_index
            current_lines = []
            continue
        if event != "end":
            continue
        if local == "TextStyle":
            style_id = node.attrib.get("ID")
            if style_id:
                style_value = node.attrib.get("FONTSTYLE", "")
                font_family = node.attrib.get("FONTFAMILY", "")
                style_tokens = set(style_value.casefold().split())
                style_is_italic = (
                    "italics" in style_tokens or "italic" in style_tokens
                )
                family_is_italic = font_name_is_explicit_italic(font_family)
                is_italic = style_is_italic or family_is_italic
                if style_is_italic:
                    recorded_style = style_value
                elif family_is_italic:
                    recorded_style = (
                        f"{style_value} {font_family}".strip()
                        if style_value
                        else font_family
                    )
                else:
                    recorded_style = style_value or font_family
                styles[style_id] = (is_italic, recorded_style)
            node.clear()
            continue
        if local == "TextLine" and current_lines is not None:
            cells = []
            for child in node:
                child_local = _local_name(child.tag)
                if child_local == "SP":
                    text = " "
                    italic = False
                    style = ""
                elif child_local == "String":
                    text = child.attrib.get("CONTENT", "")
                    referenced = child.attrib.get("STYLEREFS", "").split()
                    resolved = [styles[ref] for ref in referenced if ref in styles]
                    italic = any(item[0] for item in resolved)
                    style = " ".join(item[1] for item in resolved if item[1])
                else:
                    continue
                try:
                    left = float(child.attrib.get("HPOS", 0))
                    top = float(child.attrib.get("VPOS", 0))
                    width = float(child.attrib.get("WIDTH", 0))
                    height = float(child.attrib.get("HEIGHT", 0))
                except ValueError:
                    left = top = width = height = 0.0
                cells.append(
                    _Cell(
                        text=text,
                        italic=italic,
                        style=style,
                        left=left,
                        top=top,
                        right=left + width,
                        bottom=top + height,
                    )
                )
            record = _line_record(
                native_id=(
                    node.attrib.get("ID")
                    or f"grobid-page-{current_page_no}-line-{len(current_lines)}"
                ),
                cells=cells,
            )
            if record is not None:
                current_lines.append(record)
            node.clear()
            continue
        if local == "Page" and current_lines is not None:
            pages.append({"page_no": current_page_no, "lines": current_lines})
            current_page_no = None
            current_lines = None
            node.clear()
            continue
        if local not in {"String", "SP"}:
            node.clear()
    return _json_bytes(
        {
            "schema": NATIVE_STYLE_SCHEMA,
            "contract_version": NATIVE_STYLE_CONTRACT_VERSION,
            "source": "grobid",
            "status": "available",
            "pages": pages,
        }
    )


def _alto_native_style_bytes(alto_bytes: bytes) -> bytes:
    return _alto_native_style_source(io.BytesIO(alto_bytes))


def grobid_native_style_bytes(
    pdf_path: str | Path,
    *,
    pdfalto_path: str | Path,
    timeout_seconds: float,
) -> bytes:
    """Run GROBID's pinned PDFALTO and return compact explicit style evidence."""

    with tempfile.TemporaryDirectory(prefix="pdfx-pdfalto-") as directory:
        output_path = Path(directory) / "document.alto.xml"
        subprocess.run(
            [
                str(pdfalto_path),
                "-readingOrder",
                "-noImage",
                "-fullFontName",
                str(pdf_path),
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
        return _alto_native_style_source(output_path)


def validate_native_style_bytes(source: str, payload: bytes) -> dict:
    """Validate the compact style contract and return its decoded object."""

    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("native style sidecar must be an object")
    if value.get("schema") != NATIVE_STYLE_SCHEMA:
        raise ValueError("native style schema is invalid")
    if value.get("contract_version") != NATIVE_STYLE_CONTRACT_VERSION:
        raise ValueError("native style contract version is invalid")
    if value.get("source") != source:
        raise ValueError("native style source is invalid")
    if value.get("status") not in {"available", "unavailable"}:
        raise ValueError("native style status is invalid")
    pages = value.get("pages")
    if not isinstance(pages, list):
        raise ValueError("native style pages are invalid")
    previous_page = 0
    for page in pages:
        if not isinstance(page, dict) or type(page.get("page_no")) is not int:
            raise ValueError("native style page is invalid")
        if page["page_no"] <= previous_page or not isinstance(page.get("lines"), list):
            raise ValueError("native style page order is invalid")
        previous_page = page["page_no"]
        for line in page["lines"]:
            if not isinstance(line, dict) or not isinstance(line.get("text"), str):
                raise ValueError("native style line is invalid")
            if not isinstance(line.get("native_id"), str) or not line["native_id"]:
                raise ValueError("native style line identity is invalid")
            previous_end = 0
            for span in line.get("italic_spans", ()):
                if (
                    not isinstance(span, dict)
                    or type(span.get("start")) is not int
                    or type(span.get("end")) is not int
                    or not previous_end <= span["start"] < span["end"] <= len(line["text"])
                    or not isinstance(span.get("styles"), list)
                ):
                    raise ValueError("native style span is invalid")
                previous_end = span["end"]
    return value
