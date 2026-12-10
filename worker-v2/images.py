"""Native Docling figure image extraction with 0-based page_index and rotation metadata."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

FIGURE_LABEL_RE = re.compile(
    r"\b((?:Supplementary\s+|Supplemental\s+|Extended\s+Data\s+)?Fig(?:ure|\.)?\s*S?\d+[A-Za-z]?)\b",
    re.IGNORECASE,
)
FIGURE_NUM_RE = re.compile(r"(S?\d+)", re.IGNORECASE)


def parse_figure_label(caption: str | None) -> tuple[str | None, str | None]:
    if not caption:
        return None, None
    m = FIGURE_LABEL_RE.search(caption[:200])
    if not m:
        return None, None
    label = re.sub(r"\s+", " ", m.group(1)).strip()
    nm = FIGURE_NUM_RE.search(label)
    number = nm.group(1) if nm else None
    return label, number


def export_docling_pictures(
    doc: Any,
    images_dir: Path,
    *,
    applied_rotations: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Export native Docling picture crops as PNGs with exact v1 manifest metadata.

    Converts Docling's 1-based `prov.page_no` to v1's 0-based `page_index` and records
    any rotation applied during PDF prep so downstream consumers know exact page orientation.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    rotations = applied_rotations or {}
    exported: list[dict[str, Any]] = []

    pictures = getattr(doc, "pictures", None) or []
    per_page_counter: dict[int, int] = {}

    for pic in pictures:
        try:
            pil_img = pic.get_image(doc)
        except Exception:
            pil_img = None
        if pil_img is None:
            continue

        # Determine 0-based page_index and bounding box
        page_index = 0
        bbox: list[float] | None = None
        prov_list = getattr(pic, "prov", None) or []
        if prov_list:
            p0 = prov_list[0]
            raw_page_no = getattr(p0, "page_no", None)
            if isinstance(raw_page_no, int) and raw_page_no >= 1:
                page_index = raw_page_no - 1
            b = getattr(p0, "bbox", None)
            if b is not None:
                try:
                    # Convert Docling bottom-left PDF coordinates to v1 top-left origin when page height is known.
                    page_height: float | None = None
                    pages = getattr(doc, "pages", None)
                    if isinstance(pages, dict) and raw_page_no in pages:
                        page_size = getattr(pages[raw_page_no], "size", None)
                        if page_size is not None and getattr(page_size, "height", None):
                            page_height = float(page_size.height)
                    if page_height is not None and hasattr(b, "to_top_left_origin"):
                        b = b.to_top_left_origin(page_height)
                    bbox = [float(b.l), float(b.t), float(b.r), float(b.b)]
                except Exception:
                    bbox = None

        img_idx = per_page_counter.get(page_index, 0)
        per_page_counter[page_index] = img_idx + 1

        filename = f"_page_{page_index}_Figure_{img_idx}.png"
        out_path = images_dir / filename
        pil_img.save(out_path, format="PNG")
        size_bytes = os.path.getsize(out_path)
        width, height = pil_img.size

        caption: str | None = None
        try:
            raw_cap = pic.caption_text(doc)
            if isinstance(raw_cap, str) and raw_cap.strip():
                caption = raw_cap.strip()[:2000]
        except Exception:
            caption = None

        figure_label, figure_number = parse_figure_label(caption)

        exported.append(
            {
                "filename": filename,
                "local_path": str(out_path),
                "size_bytes": size_bytes,
                "page_index": page_index,
                "applied_rotation_deg": int(rotations.get(page_index, 0)),
                "image_width": int(width),
                "image_height": int(height),
                "bbox": bbox,
                "caption_text": caption,
                "figure_label": figure_label,
                "figure_number": figure_number,
                "marker_image_type": "Figure",
                "marker_image_index": img_idx,
            }
        )

    return exported
