"""Unit and contract tests for PDFX v2 lean worker (provenance, images, OCR converter caching)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKER_DIR = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(WORKER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.services.page_provenance import validate_merged_page_provenance_bytes
from extractor import DoclingV2Engine
from images import export_docling_pictures, parse_figure_label
from provenance import (
    V2_MERGE_CONTRACT_ID,
    MarkedSegment,
    seal_merged_page_provenance,
    sha256_hex,
    strip_segments_with_spans,
)


def test_provenance_passes_exact_v1_validator_with_non_monotonic_and_fallback():
    segments = [
        MarkedSegment(0, 1, "# Title αβγ"),
        MarkedSegment(1, 2, "Body on page 2 with *Drosophila*."),
        MarkedSegment(2, None, "Unassigned header falling back deterministically to page 2."),
        MarkedSegment(3, 1, "Footnote revisited from page 1."),
        MarkedSegment(4, 3, "Table on page 3."),
    ]
    marked = "\n\n".join(f'<pdfxseg id="{s.seg_id}"/>\n{s.text}' for s in segments) + "\n"

    clean_md, raw_spans = strip_segments_with_spans(marked, segments)
    assert "<pdfxseg" not in clean_md

    pdf_sha = sha256_hex(b"%PDF-1.7 test")
    audit_sha = sha256_hex(b'{"audit":true}')
    merged_bytes = clean_md.encode("utf-8")
    source_map = {"docling": sha256_hex(merged_bytes)}

    record, record_bytes = seal_merged_page_provenance(
        clean_md,
        raw_spans,
        pdf_sha256=pdf_sha,
        audit_sha256=audit_sha,
        source_map_sha256=source_map,
        expected_page_count=4,  # page 4 intentionally empty
    )

    # Validate directly with the exact production v1 / agr_ai_curation contract validator!
    validated = validate_merged_page_provenance_bytes(
        record_bytes,
        pdf_sha256=pdf_sha,
        merged_sha256=sha256_hex(merged_bytes),
        merged_size_bytes=len(merged_bytes),
        audit_sha256=audit_sha,
        merge_contract_id=V2_MERGE_CONTRACT_ID,
        source_map_sha256=source_map,
    )

    assert validated["schema"] == "pdfx-merged-page-provenance"
    assert validated["contract_version"] == "merged-page-provenance-v1"
    assert validated["expected_page_count"] == 4
    assert [r["page_number"] for r in validated["ranges"]] == [1, 2, 2, 1, 3]
    assert [r["method"] for r in validated["ranges"]] == [
        "direct",
        "direct",
        "deterministic_fallback",
        "direct",
        "direct",
    ]
    assert validated["record_sha256"] == record["record_sha256"]


def test_parse_figure_label_variants():
    assert parse_figure_label("Figure 1. Expression of dpp.") == ("Figure 1", "1")
    assert parse_figure_label("Fig. 2A. Mutant phenotype") == ("Fig. 2A", "2")
    assert parse_figure_label("Supplementary Figure S3. Controls") == (
        "Supplementary Figure S3",
        "S3",
    )
    assert parse_figure_label("Unlabelled gel crop") == (None, None)


def test_export_docling_pictures_uses_zero_based_page_index_and_records_rotation(tmp_path):
    class FakePic:
        def __init__(self, page_no, caption):
            self.prov = [
                SimpleNamespace(
                    page_no=page_no,
                    bbox=SimpleNamespace(l=10.0, t=20.0, r=310.0, b=220.0),
                )
            ]
            self._caption = caption

        def get_image(self, _doc):
            return Image.new("RGB", (300, 200), color="white")

        def caption_text(self, _doc):
            return self._caption

    fake_doc = SimpleNamespace(
        pictures=[
            FakePic(1, "Figure 1. Embryo staining."),
            FakePic(4, "Fig. 2. Rotated clinical table."),
        ]
    )

    exported = export_docling_pictures(
        fake_doc, tmp_path / "imgs", applied_rotations={3: 90}
    )
    assert len(exported) == 2
    assert exported[0]["filename"] == "_page_0_Figure_0.png"
    assert exported[0]["page_index"] == 0
    assert exported[0]["applied_rotation_deg"] == 0
    assert exported[0]["figure_label"] == "Figure 1"
    assert exported[0]["figure_number"] == "1"
    assert exported[0]["image_width"] == 300
    assert exported[0]["image_height"] == 200

    assert exported[1]["filename"] == "_page_3_Figure_0.png"
    assert exported[1]["page_index"] == 3
    assert exported[1]["applied_rotation_deg"] == 90
    assert exported[1]["figure_label"] == "Fig. 2"
    assert exported[1]["figure_number"] == "2"
    assert Path(exported[1]["local_path"]).exists()


def test_scanned_ocr_converters_are_cached_separately_for_extract_images():
    built = []
    engine = DoclingV2Engine(pdfx_pdf_bin="/bin/true", allow_cpu_dev=True)

    def fake_build(*, do_ocr, generate_picture_images):
        token = (do_ocr, generate_picture_images)
        built.append(token)
        return token

    engine._build_converter = fake_build
    c1 = engine._get_converter(is_scanned=True, extract_images=False)
    c2 = engine._get_converter(is_scanned=True, extract_images=True)
    assert c1 == (True, False)
    assert c2 == (True, True)
    assert c1 is not c2
    assert built == [(True, False), (True, True)]
