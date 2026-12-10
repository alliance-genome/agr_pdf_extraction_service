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


def test_empty_digital_markdown_retries_once_with_ocr_and_preserves_monotonic_stages(
    tmp_path, monkeypatch
):
    import extractor as ext_mod

    pdf_path = tmp_path / "vector_fig.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 fake vector figure")
    out_dir = tmp_path / "out"

    engine = DoclingV2Engine(pdfx_pdf_bin="/bin/fake-pdfx-pdf", allow_cpu_dev=True)
    converter_calls: list[tuple[bool, bool]] = []
    subproc_cmds: list[str] = []
    released_flags: list[bool] = []
    stages: list[tuple[str, int]] = []

    class FakeConverter:
        def __init__(self, scanned: bool):
            self.scanned = scanned

        def convert(self, _path: str):
            return SimpleNamespace(document=SimpleNamespace(kind="ocr" if self.scanned else "digital"))

    def fake_get_converter(*, is_scanned: bool, extract_images: bool):
        converter_calls.append((is_scanned, extract_images))
        return FakeConverter(is_scanned)

    def fake_serialize(doc):
        if doc.kind == "digital":
            return "", []
        return '<pdfxseg id="0"/>\n# Supplemental Figure S1\n\nOCR text recovered.\n', [
            MarkedSegment(0, 1, "# Supplemental Figure S1\n\nOCR text recovered.")
        ]

    def fake_run(cmd, **_kwargs):
        subcmd = cmd[1]
        subproc_cmds.append(subcmd)
        if subcmd == "prep":
            return SimpleNamespace(
                stdout=json.dumps({"is_scanned": False, "page_count": 1, "rotated_pages": [], "wrote_upright_pdf": False})
            )
        if subcmd == "normalize":
            Path(cmd[3]).write_text(Path(cmd[2]).read_text(encoding="utf-8"), encoding="utf-8")
            return SimpleNamespace(stdout=json.dumps({"soft_hyphens_removed": 0}))
        raise AssertionError(f"Unexpected pdfx-pdf subcommand: {cmd}")

    monkeypatch.setattr(engine, "_get_converter", fake_get_converter)
    monkeypatch.setattr(engine, "_maybe_release_memory", lambda *, used_ocr: released_flags.append(used_ocr))
    monkeypatch.setattr(ext_mod, "serialize_docling_with_segments", fake_serialize)
    monkeypatch.setattr(ext_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(ext_mod, "abc_markdown_report", lambda _md: {"valid": True, "warning_rule_ids": []})
    monkeypatch.setattr(ext_mod, "hard_abc_validation_reasons", lambda _md: ())

    res = engine.extract_pdf(
        process_id="proc-ocr-fallback",
        generation=2,
        input_pdf_path=pdf_path,
        output_dir=out_dir,
        extract_images=False,
        on_stage=lambda name, pct: stages.append((name, pct)),
    )

    assert converter_calls == [(False, False), (True, False)]
    assert subproc_cmds == ["prep", "normalize"]
    assert released_flags == [True]
    assert res["is_scanned"] is False
    assert res["consensus_metrics_json"]["used_ocr"] is True
    assert res["consensus_metrics_json"]["ocr_fallback_on_empty_digital"] is True
    assert "OCR text recovered." in Path(res["merged_md_path"]).read_text(encoding="utf-8")
    # Stage percentages must be strictly non-decreasing
    pcts = [pct for _, pct in stages]
    assert pcts == sorted(pcts), stages
    assert any(name == "docling_ocr_fallback" for name, _ in stages)


def test_empty_digital_fallback_with_extract_images_releases_digital_converter_before_ocr(
    tmp_path, monkeypatch
):
    import weakref
    import extractor as ext_mod

    pdf_path = tmp_path / "vector_fig_img.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 fake vector figure with image")
    out_dir = tmp_path / "out_img"

    engine = DoclingV2Engine(pdfx_pdf_bin="/bin/fake-pdfx-pdf", allow_cpu_dev=True)
    digital_conv_alive_at_ocr_build: list[bool] = []
    digital_ref: list[weakref.ref] = []

    class FakeConverter:
        def __init__(self, scanned: bool):
            self.scanned = scanned

        def convert(self, _path: str):
            return SimpleNamespace(
                document=SimpleNamespace(kind="ocr" if self.scanned else "digital", pictures=[])
            )

    def fake_build(*, do_ocr: bool, generate_picture_images: bool):
        assert generate_picture_images is True
        if do_ocr:
            # Verify `_digital_images_converter` was genuinely GC'd before building `_ocr_images_converter`
            digital_conv_alive_at_ocr_build.append(digital_ref[0]() is not None)
            return FakeConverter(True)
        c = FakeConverter(False)
        digital_ref.append(weakref.ref(c))
        return c

    def fake_serialize(doc):
        if doc.kind == "digital":
            return "", []
        return '<pdfxseg id="0"/>\n# Fig S2\n\nRecovered text.\n', [
            MarkedSegment(0, 1, "# Fig S2\n\nRecovered text.")
        ]

    def fake_run(cmd, **_kwargs):
        if cmd[1] == "prep":
            return SimpleNamespace(
                stdout=json.dumps({"is_scanned": False, "page_count": 1, "rotated_pages": [], "wrote_upright_pdf": False})
            )
        if cmd[1] == "normalize":
            Path(cmd[3]).write_text(Path(cmd[2]).read_text(encoding="utf-8"), encoding="utf-8")
            return SimpleNamespace(stdout=json.dumps({}))
        raise AssertionError(f"Unexpected subcmd: {cmd}")

    monkeypatch.setattr(engine, "_build_converter", fake_build)
    monkeypatch.setattr(ext_mod, "serialize_docling_with_segments", fake_serialize)
    monkeypatch.setattr(ext_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(ext_mod, "abc_markdown_report", lambda _md: {"valid": True, "warning_rule_ids": []})
    monkeypatch.setattr(ext_mod, "hard_abc_validation_reasons", lambda _md: ())

    res = engine.extract_pdf(
        process_id="proc-ocr-fallback-img",
        generation=2,
        input_pdf_path=pdf_path,
        output_dir=out_dir,
        extract_images=True,
    )
    assert digital_conv_alive_at_ocr_build == [False]
    assert res["consensus_metrics_json"]["ocr_fallback_on_empty_digital"] is True


def test_empty_ocr_retry_does_not_loop_and_initially_scanned_does_not_retry(tmp_path, monkeypatch):
    import pytest
    import extractor as ext_mod

    pdf_path = tmp_path / "blank.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 blank")

    for initial_scanned, expected_calls in [(False, [(False, False), (True, False)]), (True, [(True, False)])]:
        engine = DoclingV2Engine(pdfx_pdf_bin="/bin/fake-pdfx-pdf", allow_cpu_dev=True)
        converter_calls: list[tuple[bool, bool]] = []
        released_flags: list[bool] = []

        class BlankConverter:
            def convert(self, _path: str):
                return SimpleNamespace(document=SimpleNamespace())

        def fake_get_converter(*, is_scanned: bool, extract_images: bool):
            converter_calls.append((is_scanned, extract_images))
            return BlankConverter()

        def fake_run(cmd, **_kwargs):
            if cmd[1] == "prep":
                return SimpleNamespace(
                    stdout=json.dumps({"is_scanned": initial_scanned, "page_count": 1, "rotated_pages": [], "wrote_upright_pdf": False})
                )
            if cmd[1] == "normalize":
                Path(cmd[3]).write_text(Path(cmd[2]).read_text(encoding="utf-8"), encoding="utf-8")
                return SimpleNamespace(stdout=json.dumps({}))
            raise AssertionError(f"Unexpected subcmd: {cmd}")

        monkeypatch.setattr(engine, "_get_converter", fake_get_converter)
        monkeypatch.setattr(engine, "_maybe_release_memory", lambda *, used_ocr: released_flags.append(used_ocr))
        monkeypatch.setattr(ext_mod, "serialize_docling_with_segments", lambda _doc: ("", []))
        monkeypatch.setattr(ext_mod.subprocess, "run", fake_run)

        with pytest.raises(RuntimeError, match="empty Markdown output"):
            engine.extract_pdf(
                process_id=f"proc-blank-{initial_scanned}",
                generation=2,
                input_pdf_path=pdf_path,
                output_dir=tmp_path / f"out-{initial_scanned}",
                extract_images=False,
            )

        assert converter_calls == expected_calls
        assert released_flags == [True]
