"""Unit tests for PDFX v2 local small-LLM front-matter structural classifier."""

from __future__ import annotations

import http.client
from io import BytesIO
import json
from pathlib import Path
import sys
import urllib.error

import pytest

WORKER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = WORKER_DIR.parent
for p in (str(REPO_ROOT), str(WORKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from frontmatter import (  # noqa: E402
    apply_frontmatter_classification,
    check_frontmatter_validation_regressions,
    classify_and_apply_frontmatter,
    select_frontmatter_window,
    split_marked_blocks,
)
from provenance import (  # noqa: E402
    MarkedSegment,
    seal_merged_page_provenance,
    sha256_hex,
    strip_segments_with_spans,
)


def _try_import_abc_parsers():
    try:
        from agr_abc_document_parsers.md_reader import read_markdown
        from agr_abc_document_parsers.md_validator import validate_markdown
        from agr_abc_document_parsers.plain_text import extract_plain_text

        return read_markdown, validate_markdown, extract_plain_text
    except ImportError:
        return None


def test_hoists_real_h1_preserves_banner_and_inserts_abstract_with_provenance_and_abc_reader():
    marked = (
        '<pdfxseg id="0"/>\n# PHYSIOLOGY\n\n'
        '<pdfxseg id="1"/>\n## Light-induced remodeling of the *Drosophila* phosphoproteome\n\n'
        '<pdfxseg id="2"/>\nLucas D. Kramer, Vikki M. Weake\n\n'
        '<pdfxseg id="3"/>\nLight is an important environmental stimulus for vision and circadian rhythms.\n\n'
        '<pdfxseg id="4"/>\n## INTRODUCTION\n\n'
        '<pdfxseg id="5"/>\nBody paragraph on page 2.\n'
    )
    segments = [
        MarkedSegment(seg_id=0, page_number=1, text="# PHYSIOLOGY"),
        MarkedSegment(seg_id=1, page_number=1, text="## Light-induced remodeling"),
        MarkedSegment(seg_id=2, page_number=1, text="Lucas D. Kramer"),
        MarkedSegment(seg_id=3, page_number=1, text="Light is an important..."),
        MarkedSegment(seg_id=4, page_number=1, text="## INTRODUCTION"),
        MarkedSegment(seg_id=5, page_number=2, text="Body paragraph on page 2."),
    ]

    updated, receipt = apply_frontmatter_classification(
        marked,
        {
            "title_block_id": 1,
            "abstract_heading_id": None,
            "abstract_block_ids": [3],
            "keywords_block_id": None,
        },
        segments=segments,
    )

    assert receipt["applied"] is True
    assert receipt["title_action"] == "hoisted_h1"
    assert receipt["abstract_action"] == "inserted_heading"
    assert receipt["abstract_heading_id"] is None
    assert receipt["abstract_block_ids"] == [3]

    clean_md, spans = strip_segments_with_spans(updated, segments)
    assert clean_md.startswith(
        "# Light-induced remodeling of the *Drosophila* phosphoproteome\n\n"
        "Lucas D. Kramer, Vikki M. Weake\n\n"
        "PHYSIOLOGY\n\n"
    )
    assert "\n\n## Abstract\n\nLight is an important environmental stimulus" in clean_md

    # Verify page provenance seals cleanly across the hoisted title, byline, and inserted heading
    prov, _ = seal_merged_page_provenance(
        clean_md,
        spans,
        pdf_sha256="a" * 64,
        audit_sha256="b" * 64,
        source_map_sha256={"docling": sha256_hex(clean_md.encode("utf-8"))},
        expected_page_count=2,
    )
    assert prov["ranges"][0]["page_number"] == 1
    assert prov["ranges"][-1]["page_number"] == 2

    parsers = _try_import_abc_parsers()
    if parsers is not None:
        read_markdown, validate_markdown, extract_plain_text = parsers
        vr = validate_markdown(clean_md)
        assert vr.valid, vr.errors
        assert not vr.warnings, vr.warnings
        doc = read_markdown(clean_md)
        assert "Light-induced remodeling" in doc.title
        assert [a.surname for a in doc.authors] == ["Kramer", "Weake"]
        assert len(doc.abstract) == 1
        assert "environmental stimulus" in doc.abstract[0].text
        plain = extract_plain_text(doc)
        assert "Light-induced remodeling" in plain
        assert "environmental stimulus" in plain


def test_relabels_short_heading_only_and_never_overwrites_non_heading_prose():
    # Case 1: Existing short heading `## SUMMARY` is safely relabeled even when repeated in abstract_block_ids
    marked_h2 = (
        '<pdfxseg id="0"/>\n# iScience\n\n'
        '<pdfxseg id="1"/>\n## NAT10 inhibition corrects nuclear defects\n\n'
        '<pdfxseg id="2"/>\n## SUMMARY\n\n'
        '<pdfxseg id="3"/>\nMutations in the gene encoding tau cause dementia.\n\n'
        '<pdfxseg id="4"/>\n## INTRODUCTION\n'
    )
    segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(5)]
    out1, rec1 = apply_frontmatter_classification(
        marked_h2,
        {
            "title_block_id": 1,
            "abstract_heading_id": 2,
            "abstract_block_ids": [2],
            "keywords_block_id": None,
        },
        segments=segs,
    )
    assert rec1["applied"] is True
    assert rec1["abstract_action"] == "normalized_heading"
    assert rec1["abstract_heading_id"] == 2
    assert '<pdfxseg id="2"/>\n## Abstract\n\n' in out1
    assert "Mutations in the gene encoding tau cause dementia." in out1

    # Case 2: Scientific heading like `## *Sox2* controls differentiation` MUST NOT be overwritten
    marked_sci = (
        '<pdfxseg id="0"/>\n# Real Title\n\n'
        '<pdfxseg id="1"/>\n## *Sox2* controls differentiation\n\n'
        '<pdfxseg id="2"/>\nResult paragraph.\n\n'
        '<pdfxseg id="3"/>\n## Introduction\n'
    )
    segs_sci = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(4)]
    out_sci, rec_sci = apply_frontmatter_classification(
        marked_sci,
        {
            "title_block_id": 0,
            "abstract_heading_id": 1,
            "abstract_block_ids": [],
            "keywords_block_id": None,
        },
        segments=segs_sci,
    )
    assert "## *Sox2* controls differentiation" in out_sci
    assert rec_sci["abstract_action"] == "unchanged"

    # Case 3: Empty abstract_block_ids with non-heading abstract_heading_id honors empty selection
    marked_copy = (
        '<pdfxseg id="0"/>\n# Real Title\n\n'
        '<pdfxseg id="1"/>\nCopyright notice.\n\n'
        '<pdfxseg id="2"/>\n## Introduction\n'
    )
    segs_copy = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(3)]
    out_copy, rec_copy = apply_frontmatter_classification(
        marked_copy,
        {
            "title_block_id": 0,
            "abstract_heading_id": 1,
            "abstract_block_ids": [],
            "keywords_block_id": None,
        },
        segments=segs_copy,
    )
    assert out_copy == marked_copy
    assert rec_copy["abstract_action"] == "unchanged"

    # Case 4: Inline-headed prose paragraph in both heading_id & block_ids inserts ## Abstract non-destructively
    marked_prose = (
        '<pdfxseg id="0"/>\n# Real Title\n\n'
        '<pdfxseg id="1"/>\n*Abstract* We investigated *Drosophila* circadian rhythms in detail.\n\n'
        '<pdfxseg id="2"/>\n## Introduction\n'
    )
    segs2 = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(3)]
    out2, rec2 = apply_frontmatter_classification(
        marked_prose,
        {
            "title_block_id": 0,
            "abstract_heading_id": 1,
            "abstract_block_ids": [1],
            "keywords_block_id": None,
        },
        segments=segs2,
    )
    assert "*Abstract* We investigated *Drosophila* circadian rhythms in detail." in out2
    assert "## Abstract\n\n*Abstract* We investigated" in out2
    assert rec2["abstract_action"] == "inserted_heading"
    assert rec2["abstract_heading_id"] is None


def test_cross_page_hoist_preserves_page2_provenance_on_relabelled_summary_and_abstract():
    # Single Docling segment on page 2 contains title + ### Summary + abstract paragraph (no inner sentinels)
    marked = (
        '<pdfxseg id="0"/>\n# Banner\n\n'
        '<pdfxseg id="1"/>\n## Page Two Title\n\n'
        '### Summary\n\n'
        'Page two abstract paragraph.\n\n'
        '## Introduction\n'
    )
    segments = [
        MarkedSegment(seg_id=0, page_number=1, text="# Banner"),
        MarkedSegment(seg_id=1, page_number=2, text="## Page Two Title..."),
    ]
    out, receipt = apply_frontmatter_classification(
        marked,
        {
            "title_block_id": 1,
            "abstract_heading_id": 2,
            "abstract_block_ids": [3],
            "keywords_block_id": None,
        },
        segments=segments,
    )
    assert receipt["title_action"] == "hoisted_h1"
    assert receipt["abstract_action"] == "normalized_heading"
    clean_md, spans = strip_segments_with_spans(out, segments)
    prov, _ = seal_merged_page_provenance(
        clean_md,
        spans,
        pdf_sha256="a" * 64,
        audit_sha256="b" * 64,
        source_map_sha256={"docling": sha256_hex(clean_md.encode("utf-8"))},
        expected_page_count=2,
    )
    abs_offset = clean_md.encode("utf-8").index(b"Page two abstract paragraph.")
    abs_range = next(r for r in prov["ranges"] if r["byte_start"] <= abs_offset < r["byte_end"])
    assert abs_range["page_number"] == 2


def test_skips_abstract_insertion_on_unheaded_intro_or_h3_boundary():
    marked = (
        '<pdfxseg id="0"/>\n# Asymmetric division sustains stem cell heterogeneity\n\n'
        '<pdfxseg id="1"/>\nThe stem cell niche supports self-renewal in this study.\n\n'
        '<pdfxseg id="2"/>\nUnheaded introduction paragraph that must not be swallowed into Abstract.\n\n'
        '<pdfxseg id="3"/>\n## Results\n'
    )
    segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(4)]
    out, receipt = apply_frontmatter_classification(
        marked,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [1],
            "keywords_block_id": None,
        },
        segments=segs,
    )
    assert out == marked
    assert receipt["abstract_action"] == "unchanged"

    # H3 heading does NOT terminate ## Abstract in md_reader.py — must skip!
    marked_h3 = (
        '<pdfxseg id="0"/>\n# Title\n\n'
        '<pdfxseg id="1"/>\nAbstract paragraph.\n\n'
        '<pdfxseg id="2"/>\n### Background\n\n'
        '<pdfxseg id="3"/>\nBody paragraph.\n'
    )
    out_h3, rec_h3 = apply_frontmatter_classification(
        marked_h3,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [1],
            "keywords_block_id": None,
        },
        segments=segs,
    )
    assert out_h3 == marked_h3
    assert rec_h3["abstract_action"] == "unchanged"


def test_real_warning_regression_gate_catches_new_s04_warning():
    # Always verify the exact `warning_rule_ids` dict contract even without optional packages
    reasons_contract = check_frontmatter_validation_regressions(
        "base",
        "cand",
        hard_reasons_fn=lambda _md: [],
        report_fn=lambda md: {"warning_rule_ids": [] if md == "base" else ["S04"]},
    )
    assert reasons_contract == ["new_warning:S04"]

    parsers = _try_import_abc_parsers()
    if parsers is None:
        return
    import importlib.util

    policy_path = REPO_ROOT / "app" / "services" / "abc_markdown_policy.py"
    spec = importlib.util.spec_from_file_location("_abc_markdown_policy_test", policy_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    baseline = "# Title\n\n## Highlights\n\n- Point 1\n\nUnheaded abstract.\n\n## Introduction\n\nBody.\n"
    candidate = "# Title\n\n## Highlights\n\n- Point 1\n\n## Abstract\n\nUnheaded abstract.\n\n## Introduction\n\nBody.\n"
    if not mod.hard_abc_validation_reasons(baseline):
        reasons = check_frontmatter_validation_regressions(
            baseline,
            candidate,
            hard_reasons_fn=mod.hard_abc_validation_reasons,
            report_fn=mod.abc_markdown_report,
        )
        assert "new_warning:S04" in reasons
    else:
        # When running against an uninstalled source checkout via PYTHONPATH, exercise
        # validate_markdown directly through the exact warning_rule_ids shape.
        _, validate_markdown, _ = parsers
        reasons = check_frontmatter_validation_regressions(
            baseline,
            candidate,
            hard_reasons_fn=lambda md: [e.rule_id for e in validate_markdown(md).errors],
            report_fn=lambda md: {"warning_rule_ids": [w.rule_id for w in validate_markdown(md).warnings]},
        )
        assert "new_warning:S04" in reasons


def test_never_inserts_duplicate_abstract_and_handles_unsorted_ids_and_whitespace():
    # Existing ## Abstract later in document prevents duplicate insertion
    marked_dup = (
        '<pdfxseg id="0"/>\n# Real Title\n\n'
        '<pdfxseg id="1"/>\nPreamble summary.\n\n'
        '<pdfxseg id="2"/>\n## Abstract\n\n'
        '<pdfxseg id="3"/>\nReal abstract.\n'
    )
    segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(4)]
    out_dup, rec_dup = apply_frontmatter_classification(
        marked_dup,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [1],
            "keywords_block_id": None,
        },
        segments=segs,
    )
    assert out_dup == marked_dup
    assert rec_dup["applied"] is False

    # Unsorted abstract_block_ids [2, 1] + leading horizontal space on title block
    marked_unsorted = (
        '<pdfxseg id="0"/>\n  ## Real Title\n\n'
        '<pdfxseg id="1"/>\nPurpose: First abstract block.\n\n'
        '<pdfxseg id="2"/>\nConclusion: Second abstract block.\n\n'
        '<pdfxseg id="3"/>\n## Introduction\n'
    )
    out_u, rec_u = apply_frontmatter_classification(
        marked_unsorted,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [2, 1],
            "keywords_block_id": None,
        },
        segments=segs,
    )
    assert out_u.startswith('<pdfxseg id="0"/>\n# Real Title\n\n')
    assert '<pdfxseg id="1"/>\n## Abstract\n\nPurpose: First abstract block.' in out_u
    assert rec_u["abstract_block_ids"] == [1, 2]


def test_structural_page_window_uses_segment_pages_without_keyword_cutoffs():
    # Even if `## Background` appears early on page 1, page-based window keeps all page 1-2 blocks
    # and stops strictly at page 3 (zero regex/word-list heuristics).
    marked = (
        '<pdfxseg id="0"/>\n# Title\n\n'
        '<pdfxseg id="1"/>\n' + ("A" * 450) + "\n\n"
        '<pdfxseg id="2"/>\n## Background\n\n'
        '<pdfxseg id="3"/>\nStructured abstract methods on page 2.\n\n'
        '<pdfxseg id="4"/>\nBody paragraph on page 3.\n'
    )
    segs = [
        MarkedSegment(seg_id=0, page_number=1, text=""),
        MarkedSegment(seg_id=1, page_number=1, text=""),
        MarkedSegment(seg_id=2, page_number=1, text=""),
        MarkedSegment(seg_id=3, page_number=2, text=""),
        MarkedSegment(seg_id=4, page_number=3, text=""),
    ]
    _, all_blocks = split_marked_blocks(marked, segments=segs)
    window = select_frontmatter_window(all_blocks)
    assert [b.block_id for b in window] == [0, 1, 2, 3]


def test_malformed_envelopes_incomplete_reads_and_invalid_ids_fail_open_without_partial_edits(
    monkeypatch,
):
    marked = '<pdfxseg id="0"/>\n# Title\n\n<pdfxseg id="1"/>\nAbstract.\n\n<pdfxseg id="2"/>\n## Intro\n'
    segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(3)]

    # Disabled
    out, info = classify_and_apply_frontmatter(marked, llm_base_url=None, segments=segs)
    assert out == marked and info["status"] == "disabled"

    # Malformed HTTP envelopes and partial/invalid JSON payloads must NEVER crash or partially edit
    bad_envelopes = [
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": json.dumps({"title_block_id": 99, "abstract_heading_id": None, "abstract_block_ids": [1], "keywords_block_id": None})}}]},
        {"choices": [{"message": {"content": json.dumps({"title_block_id": 0, "abstract_block_ids": [1]})}}]},
        {"choices": [{"message": {"content": json.dumps({"title_block_id": True, "abstract_heading_id": None, "abstract_block_ids": [], "keywords_block_id": None})}}]},
        {"choices": [{"message": {"content": json.dumps({"title_block_id": 0, "abstract_heading_id": None, "abstract_block_ids": [], "keywords_block_id": 99})}}]},
    ]
    for env in bad_envelopes:
        monkeypatch.setattr(
            "frontmatter.urllib.request.urlopen",
            lambda *_a, _env=env, **_kw: BytesIO(json.dumps(_env).encode("utf-8")),
        )
        out_b, info_b = classify_and_apply_frontmatter(
            marked, llm_base_url="http://127.0.0.1:8090", segments=segs
        )
        assert out_b == marked
        assert info_b["status"] == "fallback_error"

    # http.client.IncompleteRead (not an OSError) must also fail open cleanly
    def _raise_incomplete(*_a, **_kw):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr("frontmatter.urllib.request.urlopen", _raise_incomplete)
    out_i, info_i = classify_and_apply_frontmatter(
        marked, llm_base_url="http://127.0.0.1:8090", segments=segs
    )
    assert out_i == marked
    assert info_i["status"] == "fallback_error"
    assert info_i["error_type"] == "IncompleteRead"

    # Validation warning/error gate rejects regressions cleanly
    monkeypatch.setattr(
        "frontmatter.query_frontmatter_llm",
        lambda *_a, **_kw: (
            {
                "title_block_id": 0,
                "abstract_heading_id": None,
                "abstract_block_ids": [1],
                "keywords_block_id": None,
            },
            12.3,
        ),
    )
    out_v, info_v = classify_and_apply_frontmatter(
        marked,
        llm_base_url="http://127.0.0.1:8090",
        segments=segs,
        validate_fn=lambda _base, _cand: ["new_warning:S04"],
    )
    assert out_v == marked
    assert info_v["status"] == "fallback_validation"
    assert info_v["applied"] is False


def test_keywords_normalization_unlocks_unheaded_abstract_and_preserves_delimiters_and_guards():
    # Case 1: GENETICS/G3 layout — plain `Keywords:` between unheaded abstract and `## Introduction`
    marked = (
        '<pdfxseg id="0"/>\n# Microtubule acetylation in *Drosophila*\n\n'
        '<pdfxseg id="1"/>\nJane Doe, John Smith\n\n'
        '<pdfxseg id="2"/>\nTubulin acetylation regulates axon patterning in the mushroom body.\n\n'
        '<pdfxseg id="3"/>\nKeywords: microtubule; *Drosophila*; tau; mushroom body\n\n'
        '<pdfxseg id="4"/>\n## Introduction\n'
    )
    segs = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(5)]
    out, receipt = apply_frontmatter_classification(
        marked,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [2],
            "keywords_block_id": 3,
        },
        segments=segs,
    )
    assert receipt["applied"] is True
    assert receipt["keywords_action"] == "normalized"
    assert receipt["keywords_block_id"] == 3
    assert receipt["abstract_action"] == "inserted_heading"
    assert '<pdfxseg id="2"/>\n## Abstract\n\nTubulin acetylation' in out
    assert '<pdfxseg id="3"/>\n**Keywords:** microtubule; *Drosophila*; tau; mushroom body\n' in out

    parsers = _try_import_abc_parsers()
    if parsers is not None:
        read_markdown, validate_markdown, _ = parsers
        clean_md, _ = strip_segments_with_spans(out, segs)
        vr = validate_markdown(clean_md)
        assert vr.valid and not vr.warnings, (vr.errors, vr.warnings)
        doc = read_markdown(clean_md)
        assert len(doc.abstract) == 1
        assert "Tubulin acetylation" in doc.abstract[0].text
        assert doc.keywords == ["microtubule; *Drosophila*; tau; mushroom body"]

    # Case 2: Unlabeled PNAS pipe-separated keyword bar prepends `**Keywords:** ` verbatim
    pnas = (
        '<pdfxseg id="0"/>\n# Neural plasticity\n\n'
        '<pdfxseg id="1"/>\nmicroRNA | *Drosophila* | synapse plasticity\n\n'
        '<pdfxseg id="2"/>\n## Significance\n'
    )
    segs3 = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(3)]
    out_pnas, rec_pnas = apply_frontmatter_classification(
        pnas,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [],
            "keywords_block_id": 1,
        },
        segments=segs3,
    )
    assert rec_pnas["keywords_action"] == "normalized"
    assert '<pdfxseg id="1"/>\n**Keywords:** microRNA | *Drosophila* | synapse plasticity\n' in out_pnas

    # Case 3: Prefix variants (`KEY WORDS:`, `*Keywords*`, `Keywords `, colon-inside-emphasis, bare labels)
    for raw_kw, expected_kw in [
        ("KEY WORDS: Tauopathy, Fly model", "**Keywords:** Tauopathy, Fly model"),
        ("*Keywords* Drosophila, clock neurons", "**Keywords:** Drosophila, clock neurons"),
        ("*Keywords:* tau, *Drosophila*", "**Keywords:** tau, *Drosophila*"),
        ("**KEYWORDS:** tau, *Drosophila*", "**Keywords:** tau, *Drosophila*"),
        ("**Key words:** a; b", "**Keywords:** a; b"),
        ("Keywords:*Drosophila*, tau", "**Keywords:** *Drosophila*, tau"),
        ("Keywords DBP deficiency · *Mfe2*", "**Keywords:** DBP deficiency · *Mfe2*"),
    ]:
        sample = f'<pdfxseg id="0"/>\n# Title\n\n<pdfxseg id="1"/>\n{raw_kw}\n'
        out_v, rec_v = apply_frontmatter_classification(
            sample,
            {
                "title_block_id": 0,
                "abstract_heading_id": None,
                "abstract_block_ids": [],
                "keywords_block_id": 1,
            },
            segments=segs3[:2],
        )
        assert rec_v["keywords_action"] == "normalized", raw_kw
        assert f'<pdfxseg id="1"/>\n{expected_kw}\n' in out_v

    for bare_kw in ("Keywords:", "**Keywords:**", "*Keywords:*"):
        sample = f'<pdfxseg id="0"/>\n# Title\n\n<pdfxseg id="1"/>\n{bare_kw}\n'
        out_bare, rec_bare = apply_frontmatter_classification(
            sample,
            {
                "title_block_id": 0,
                "abstract_heading_id": None,
                "abstract_block_ids": [],
                "keywords_block_id": 1,
            },
            segments=segs3[:2],
        )
        assert out_bare == sample
        assert rec_bare["keywords_action"] == "unchanged"

    # Case 4: Heading `## KEYWORDS`, block after `## Keywords:` heading, and watermark title are skipped
    guarded = (
        '<pdfxseg id="0"/>\n1234567890();,:\n\n'
        '<pdfxseg id="1"/>\n## Keywords:\n\n'
        '<pdfxseg id="2"/>\nphenotypic plasticity, evolution\n\n'
        '<pdfxseg id="3"/>\n## KEYWORDS\n'
    )
    segs4 = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(4)]
    out_g1, rec_g1 = apply_frontmatter_classification(
        guarded,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [],
            "keywords_block_id": 2,
        },
        segments=segs4,
    )
    assert out_g1 == guarded
    assert rec_g1["title_action"] == "unchanged"
    assert rec_g1["keywords_action"] == "unchanged"

    out_g2, rec_g2 = apply_frontmatter_classification(
        guarded,
        {
            "title_block_id": None,
            "abstract_heading_id": None,
            "abstract_block_ids": [],
            "keywords_block_id": 3,
        },
        segments=segs4,
    )
    assert out_g2 == guarded
    assert rec_g2["keywords_action"] == "unchanged"

    # Case 5: Case-sensitive `_MD_READER_KEYWORDS_RE` refuses `**KEYWORDS:**` as abstract boundary
    upper_kw = (
        '<pdfxseg id="0"/>\n# Title\n\n'
        '<pdfxseg id="1"/>\nAbstract text.\n\n'
        '<pdfxseg id="2"/>\n**KEYWORDS:** a, b\n\n'
        '<pdfxseg id="3"/>\n## Introduction\n'
    )
    out_uk, rec_uk = apply_frontmatter_classification(
        upper_kw,
        {
            "title_block_id": 0,
            "abstract_heading_id": None,
            "abstract_block_ids": [1],
            "keywords_block_id": None,
        },
        segments=segs4,
    )
    assert out_uk == upper_kw
    assert rec_uk["abstract_action"] == "unchanged"


def test_review_hardening_edge_cases():
    segs4 = [MarkedSegment(seg_id=i, page_number=1, text="") for i in range(4)]

    # 1. Indented H2 or tab-after-## does NOT terminate ## Abstract in md_reader.py
    for bad_h2 in ("  ## Introduction", "##\tIntroduction"):
        sample = f'<pdfxseg id="0"/>\n# Title\n\n<pdfxseg id="1"/>\nAbstract.\n\n<pdfxseg id="2"/>\n{bad_h2}\n'
        out, rec = apply_frontmatter_classification(
            sample,
            {
                "title_block_id": 0,
                "abstract_heading_id": None,
                "abstract_block_ids": [1],
                "keywords_block_id": None,
            },
            segments=segs4[:3],
        )
        assert out == sample
        assert rec["abstract_action"] == "unchanged"

    # 2. Empty abstract_block_ids with ### Summary must NOT promote unselected prose
    summary_empty = (
        '<pdfxseg id="0"/>\n# Title\n\n'
        '<pdfxseg id="1"/>\n### Summary\n\n'
        '<pdfxseg id="2"/>\nUnselected prose.\n\n'
        '<pdfxseg id="3"/>\n## Results\n'
    )
    out_se, rec_se = apply_frontmatter_classification(
        summary_empty,
        {
            "title_block_id": 0,
            "abstract_heading_id": 1,
            "abstract_block_ids": [],
            "keywords_block_id": None,
        },
        segments=segs4,
    )
    assert out_se == summary_empty
    assert rec_se["abstract_action"] == "unchanged"

    # 3. Title + byline + numbered affiliation hoisted together (and EOF hoist keeps single trailing LF)
    eof_affil = (
        '<pdfxseg id="0"/>\n# Banner\n\n'
        '<pdfxseg id="1"/>\n## Real Title\n\n'
        '<pdfxseg id="2"/>\nJane Doe<sup>1</sup>, John Smith<sup>1</sup>\n\n'
        '<pdfxseg id="3"/>\n1. Department of Biology, University X\n'
    )
    out_ea, rec_ea = apply_frontmatter_classification(
        eof_affil,
        {
            "title_block_id": 1,
            "abstract_heading_id": None,
            "abstract_block_ids": [],
            "keywords_block_id": None,
        },
        segments=segs4,
    )
    assert rec_ea["title_action"] == "hoisted_h1"
    assert out_ea.endswith("Banner\n") and not out_ea.endswith("\n\n")
    parsers = _try_import_abc_parsers()
    if parsers is not None:
        read_markdown, validate_markdown, _ = parsers
        clean_ea, _ = strip_segments_with_spans(out_ea, segs4)
        vr = validate_markdown(clean_ea)
        assert vr.valid and not vr.warnings, (vr.errors, vr.warnings)
        doc = read_markdown(clean_ea)
        assert doc.authors and doc.authors[0].affiliations == ["Department of Biology, University X"]

    # 4. Per-rule warning count regression (`["S03"]` -> `["S03", "S03"]`)
    count_reasons = check_frontmatter_validation_regressions(
        "base",
        "cand",
        hard_reasons_fn=lambda _md: [],
        report_fn=lambda md: {"warning_rule_ids": ["S03"] if md == "base" else ["S03", "S03"]},
    )
    assert count_reasons == ["new_warning:S03"]

    # 5. Validator exception fails open cleanly instead of crashing extraction
    def _boom(_b, _c):
        raise RuntimeError("validator crash")

    sample = '<pdfxseg id="0"/>\n# Title\n\n<pdfxseg id="1"/>\nAbstract.\n\n<pdfxseg id="2"/>\n## Intro\n'
    import frontmatter as _fm

    orig = _fm.query_frontmatter_llm
    try:
        _fm.query_frontmatter_llm = lambda *_a, **_kw: (
            {
                "title_block_id": 0,
                "abstract_heading_id": None,
                "abstract_block_ids": [1],
                "keywords_block_id": None,
            },
            5.0,
        )
        out_err, rec_err = classify_and_apply_frontmatter(
            sample,
            llm_base_url="http://127.0.0.1:8090",
            segments=segs4[:3],
            validate_fn=_boom,
        )
        assert out_err == sample
        assert rec_err["status"] == "fallback_error"
        assert rec_err["error_type"] == "RuntimeError"
        assert rec_err["applied"] is False
    finally:
        _fm.query_frontmatter_llm = orig
