import hashlib
import json
from dataclasses import replace

import pytest

from app.services.document_skeleton import (
    NativeEmphasisSpan,
    NativeStructureArtifact,
    _copy_audit_interval,
    _final_projection_targets,
    _projection_claim_inventory,
    build_document_skeleton,
    choose_document_skeleton,
    load_runtime_native_structures,
    native_heading_hints,
    native_occurrence_hints,
    project_native_emphasis,
    reconcile_document_transformations,
    render_document_skeleton,
    render_document_role_slots,
)
from app.services.merge_artifact import _validate_audit
from app.services.source_contracts import ConsensusContractError, SourceArtifact
from app.services.source_merge import scan_structural_units
from app.services.native_extractor_artifact import (
    native_artifact_path,
    persist_native_extractor_artifact,
    sha256_file,
)
from app.services.native_style import unavailable_native_style_bytes
from app.services.page_provenance import build_source_page_provenance_bytes


def _native(source, markdown, value, native_style=None):
    if isinstance(value, dict):
        value = json.dumps(value).encode("utf-8")
    if isinstance(native_style, dict):
        native_style = json.dumps(native_style).encode("utf-8")
    return NativeStructureArtifact.for_test(
        source, markdown, value, native_style
    )


def _audit(artifact):
    return [{
        "output_byte_start": 0,
        "output_byte_end": len(artifact.raw_utf8),
        "source": artifact.source,
        "artifact_digest": artifact.digest,
        "source_byte_start": 0,
        "source_byte_end": len(artifact.raw_utf8),
        "candidate_id": None,
        "region_id": None,
        "decision_method": "baseline_fallback",
    }]


def test_source_audit_interval_remains_exactly_sliceable():
    artifact = SourceArtifact.from_text("marker", "abcdef")
    output = bytearray()
    rewritten = []

    _copy_audit_interval(
        output, rewritten, artifact.raw_utf8, _audit(artifact), 1, 5
    )

    assert bytes(output) == b"bcde"
    assert rewritten[0]["source_byte_start"] == 1
    assert rewritten[0]["source_byte_end"] == 5
    _validate_audit(bytes(output), rewritten, {"marker": artifact})


@pytest.mark.parametrize("boundary", range(1, 4))
def test_copy_rejects_every_partial_numbered_marker_before_writing(boundary):
    artifact = SourceArtifact.from_text("marker", "12. Reference\n")
    marker = artifact.raw_utf8[:4]
    audit = [
        {
            "output_byte_start": 0,
            "output_byte_end": 4,
            "source": "deterministic_markup",
            "artifact_digest": hashlib.sha256(marker).hexdigest(),
            "source_byte_start": 0,
            "source_byte_end": 4,
            "candidate_id": None,
            "region_id": None,
            "decision_method": "deterministic",
            "transformation": "alliance_reference_marker",
        },
        {
            "output_byte_start": 4,
            "output_byte_end": len(artifact.raw_utf8),
            "source": "marker",
            "artifact_digest": artifact.digest,
            "source_byte_start": 4,
            "source_byte_end": len(artifact.raw_utf8),
            "candidate_id": None,
            "region_id": None,
            "decision_method": "baseline_fallback",
        },
    ]
    output = bytearray()

    with pytest.raises(
        ConsensusContractError,
        match="cannot split deterministic markup atom",
    ):
        _copy_audit_interval(
            output, [], artifact.raw_utf8, audit, boundary, len(artifact.raw_utf8)
        )

    assert output == b""


def _style(source, text, start, end):
    return {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": source,
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [{
                "native_id": f"{source}-line-1",
                "text": text,
                "italic_spans": [{
                    "start": start,
                    "end": end,
                    "styles": ["Times-Italic"],
                }],
            }],
        }],
    }


def _marker_native_with_italic_paragraph(
    artifact, *, before, paragraph_html, after
):
    return _native(
        "marker",
        artifact,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/Text/0",
                        "block_type": "Text",
                        "html": f"<p>{before}</p>",
                    },
                    {
                        "id": "/page/0/Text/1",
                        "block_type": "Text",
                        "html": f"<p>{paragraph_html}</p>",
                    },
                    {
                        "id": "/page/0/Text/2",
                        "block_type": "Text",
                        "html": f"<p>{after}</p>",
                    },
                ],
            }],
        },
    )


def _audit_with_heading_candidate(artifact, label, candidate_id):
    heading = next(
        unit
        for unit in scan_structural_units(artifact)
        if unit.unit_type == "heading"
        and label in artifact.raw_utf8[unit.byte_start:unit.byte_end].decode()
    )
    ranges = [
        (0, heading.byte_start, None),
        (heading.byte_start, heading.byte_end, candidate_id),
        (heading.byte_end, len(artifact.raw_utf8), None),
    ]
    return [
        {
            "output_byte_start": start,
            "output_byte_end": end,
            "source": artifact.source,
            "artifact_digest": artifact.digest,
            "source_byte_start": start,
            "source_byte_end": end,
            "candidate_id": bound_candidate,
            "region_id": None,
            "decision_method": "model_selected" if bound_candidate else "baseline_fallback",
        }
        for start, end, bound_candidate in ranges
        if end > start
    ]


@pytest.mark.parametrize(
    ("source", "native_value", "body_native_id", "body_page"),
    [
        (
            "grobid",
            b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>
            <titleStmt><title xml:id="title-1">A scientific article title</title></titleStmt>
            </fileDesc></teiHeader><text><body><div><head xml:id="head-1">Results</head>
            <p xml:id="body-1" coords="2,0,0,1,1">Body.</p></div></body></text></TEI>""",
            "body-1",
            2,
        ),
        (
            "docling",
            {
                "schema_name": "DoclingDocument",
                "texts": [
                    {"self_ref": "#/texts/0", "label": "title", "text": "A scientific article title"},
                    {"self_ref": "#/texts/1", "label": "section_header", "level": 1, "text": "Results"},
                    {"self_ref": "#/texts/2", "label": "text", "text": "Body.", "prov": [{"page_no": 2}]},
                ],
            },
            "#/texts/2",
            2,
        ),
        (
            "marker",
            {
                "block_type": "Document",
                "children": [{
                    "block_type": "Page",
                    "children": [
                        {"id": "/page/0/Title/0", "block_type": "Title", "html": "<h1>A scientific article title</h1>"},
                        {"id": "/page/0/SectionHeader/1", "block_type": "SectionHeader", "html": "<h2>Results</h2>"},
                        {"id": "/page/1/Text/0", "block_type": "Text", "html": "<p>Body.</p>", "page_id": 1},
                    ],
                }],
            },
            "/page/1/Text/0",
            2,
        ),
    ],
)
def test_native_adapters_drive_one_coherent_skeleton(
    source, native_value, body_native_id, body_page
):
    artifact = SourceArtifact.from_text(
        source,
        "## REVIEW\n\n## A scientific article title\n\n# Results\n\nBody.\n",
    )
    native = _native(source, artifact, native_value)

    hints = native_heading_hints(native)
    skeleton = build_document_skeleton(artifact, native)
    rendered, audit, events = render_document_skeleton(
        artifact.text, _audit(artifact), skeleton
    )

    assert [hint.role for hint in hints] == ["title", "section"]
    assert skeleton.title_proven is True
    assert [heading.final_level for heading in skeleton.headings] == [0, 1, 2]
    assert rendered == "REVIEW\n\n# A scientific article title\n\n## Results\n\nBody.\n"
    assert len(events) == 3
    assert audit[0]["source_byte_start"] > 0
    assert audit[-1]["output_byte_end"] == len(rendered.encode("utf-8"))
    body_occurrence = next(
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.native_id == body_native_id
    )
    assert body_occurrence.native_order is not None
    assert body_occurrence.page_no == body_page
    assert artifact.raw_utf8[
        body_occurrence.source_byte_start : body_occurrence.source_byte_end
    ].decode().strip() == "Body."


@pytest.mark.parametrize(
    ("source", "native_value", "expected_payload"),
    [
        (
            "grobid",
            b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div>
            <head>Results</head><p xml:id="body-1">Gene <hi rend="italic">dpp</hi>.</p>
            </div></body></text></TEI>""",
            "dpp",
        ),
        (
            "docling",
            {
                "schema_name": "DoclingDocument",
                "texts": [
                    {"self_ref": "#/texts/0", "label": "section_header", "text": "Results"},
                    {
                        "self_ref": "#/texts/1",
                        "label": "text",
                        "text": "Gene dpp.",
                        "formatting": {"italic": True},
                    },
                ],
            },
            "Gene dpp.",
        ),
        (
            "marker",
            {
                "block_type": "Document",
                "children": [{
                    "block_type": "Page",
                    "children": [
                        {"id": "/page/0/SectionHeader/0", "block_type": "SectionHeader", "html": "<h2>Results</h2>"},
                        {"id": "/page/0/Text/1", "block_type": "Text", "html": "<p>Gene <i>dpp</i>.</p>"},
                    ],
                }],
            },
            "dpp",
        ),
    ],
)
def test_explicit_native_body_italics_are_bound_to_the_mapped_occurrence(
    source, native_value, expected_payload
):
    artifact = SourceArtifact.from_text(
        source,
        "## Results\n\nGene *dpp*.\n",
    )
    native = _native(source, artifact, native_value)

    skeleton = build_document_skeleton(artifact, native)
    body = next(
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.unit_type == "paragraph"
    )

    native_hint = next(
        hint
        for hint in native_occurrence_hints(native)
        if hint.native_emphasis_count
    )
    assert native_hint.native_visible_text is not None
    assert len(native_hint.native_emphasis_spans) == 1
    native_span = native_hint.native_emphasis_spans[0]
    assert native_hint.native_visible_text[
        native_span.visible_start : native_span.visible_end
    ] == expected_payload
    assert body.native_emphasis_count == 1
    assert body.native_visible_text == native_hint.native_visible_text
    assert body.native_emphasis_spans == native_hint.native_emphasis_spans
    assert skeleton.native_body_emphasis_count == 1
    assert skeleton.mapped_native_body_emphasis_count == 1


def test_docling_absent_formatting_and_grobid_reference_style_are_not_body_evidence():
    docling = SourceArtifact.from_text("docling", "## Results\n\nGene *dpp*.\n")
    docling_native = _native(
        "docling",
        docling,
        {
            "schema_name": "DoclingDocument",
            "texts": [
                {"self_ref": "#/texts/0", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/1", "label": "text", "text": "Gene dpp."},
            ],
        },
    )
    grobid = SourceArtifact.from_text(
        "grobid",
        "## References\n\nSmith. *Journal Name*.\n",
    )
    grobid_native = _native(
        "grobid",
        grobid,
        b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><div>
        <head>References</head><listBibl><biblStruct xml:id="ref-1"><analytic>
        <author><persName><surname>Smith</surname></persName></author></analytic>
        <monogr><title level="j">Journal Name</title></monogr></biblStruct></listBibl>
        </div></back></text></TEI>""",
    )

    assert all(
        hint.native_emphasis_count == 0
        for hint in native_occurrence_hints(docling_native)
    )
    assert all(
        hint.native_emphasis_count == 0
        for hint in native_occurrence_hints(grobid_native)
    )


def test_native_soft_hyphens_do_not_block_style_mapping_to_normalized_markdown():
    artifact = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\nThe wing-specific dpp works.\n"
    )
    native_line = "The wing-\u00ad specific dpp works."
    italic_start = native_line.index("dpp")
    style = _style("docling", native_line, italic_start, italic_start + 3)
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {
                "children": [
                    {"$ref": "#/texts/0"},
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/texts/2"},
                ]
            },
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {
                    "self_ref": "#/texts/1",
                    "label": "text",
                    "text": "Results",
                    "prov": [{"page_no": 1}],
                },
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": native_line,
                    "prov": [{"page_no": 1}],
                },
            ],
        },
        style,
    )

    skeleton = build_document_skeleton(artifact, native)

    assert skeleton.native_body_emphasis_count == 1
    assert skeleton.mapped_native_body_emphasis_count == 1
    assert skeleton.unmapped_native_style_emphasis_count == 0


def test_docling_native_style_line_maps_and_projects_without_changing_visible_text():
    artifact = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\nGene dpp works.\n\n...\n"
    )
    style = _style("docling", "Gene dpp works.", 5, 8)
    style["pages"][0]["lines"].append({
        "native_id": "docling-unmatched-line",
        "text": "...",
        "italic_spans": [{
            "start": 0,
            "end": 3,
            "styles": ["Times-Italic"],
        }],
    })
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {
                "children": [
                    {"$ref": "#/texts/0"},
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/texts/2"},
                ]
            },
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {
                    "self_ref": "#/texts/1",
                    "label": "text",
                    "text": "Results",
                    "prov": [{"page_no": 1}],
                },
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": "Gene dpp works.",
                    "prov": [{"page_no": 1}],
                },
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)

    assert len(skeleton.native_style_occurrences) == 1
    assert skeleton.native_body_emphasis_count == 1
    assert skeleton.mapped_native_body_emphasis_count == 1
    assert skeleton.native_style_emphasis_count == 2
    assert skeleton.mapped_native_style_emphasis_count == 1
    assert skeleton.unmapped_native_style_emphasis_count == 1
    assert skeleton.auxiliary_native_style_body_emphasis_count == 1
    assert tuple(
        hint.native_id for hint in skeleton.unmapped_native_style_occurrences
    ) == ("docling-unmatched-line",)

    rendered, audit, events = project_native_emphasis(
        artifact.text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )

    assert rendered == "# Title\n\n## Results\n\nGene *dpp* works.\n\n...\n"
    assert rendered.replace("*", "") == artifact.text
    projected = [
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    ]
    assert len(projected) == 1
    assert projected[0]["donor_source"] == "docling"
    assert projected[0]["native_style_digest"] == native.native_style_digest
    assert any(entry.get("transformation") == "native_emphasis_projection" for entry in audit)


def test_identity_empty_style_claim_is_raw_unmapped_and_not_body_evidence():
    artifact = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\n...\n"
    )
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/texts/1"},
                {"$ref": "#/texts/2"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "..."},
            ],
        },
        _style("docling", "...", 0, 3),
    )

    skeleton = build_document_skeleton(artifact, native)

    assert skeleton.native_style_emphasis_count == 1
    assert skeleton.mapped_native_style_emphasis_count == 0
    assert skeleton.unmapped_native_style_emphasis_count == 1
    assert skeleton.auxiliary_native_style_body_emphasis_count == 1
    assert len(skeleton.unmapped_native_style_occurrences) == 1
    assert skeleton.native_body_emphasis_count == 0
    assert skeleton.mapped_native_body_emphasis_count == 0


def test_positive_style_inventory_keeps_protected_and_auxiliary_ledgers_separate():
    artifact = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\nGene dpp works.\n\nAux *extra*.\n"
    )
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/texts/1"},
                {"$ref": "#/texts/2"},
                {"$ref": "#/texts/3"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": "Gene dpp works.",
                    "formatting": {"italic": True},
                },
                {"self_ref": "#/texts/3", "label": "text", "text": "Aux extra."},
            ],
        },
        _style("docling", "No matching source line", 3, 11),
    )
    skeleton = build_document_skeleton(artifact, native)

    inventory = _projection_claim_inventory(
        {"docling": skeleton}, {"docling": artifact}
    )
    claims = [
        claim
        for donor in inventory.donors["docling"]
        for claim in donor.claims
    ] + [claim for claim, _reason in inventory.unplaced["docling"]]

    assert len(inventory.protected_claim_ids) == skeleton.native_body_emphasis_count == 1
    assert len(inventory.auxiliary_claim_ids) == 2
    assert {claim.evidence_kind for claim in claims if not claim.protected} == {
        "native_style",
        "source_markdown",
    }
    assert not set(inventory.protected_claim_ids) & set(
        inventory.auxiliary_claim_ids
    )


def test_final_style_targets_are_scanned_without_source_audit_admission():
    text = (
        "# Title\n\n## Results\n\n"
        "Composite Gene *dpp* and [wg](https://example.org/wg).\n\n"
        + ("A" * 20_001)
        + "\n\n## References\n\nReference payload.\n"
    )

    targets = _final_projection_targets(text)

    assert len(targets) == 4
    assert targets[0].occurrence.unit_type == "heading"
    assert targets[1].occurrence.unit_type == "heading"
    styled = targets[2]
    assert styled.source == "final"
    assert styled.visible == "Composite Gene dpp and wg."
    assert len(styled.existing_emphasis_occurrence_ids) == 1
    start, end = styled.existing_emphasis_spans[0]
    assert styled.visible[start:end] == "dpp"
    assert len(targets[3].visible) == 20_001
    assert all(target.visible != "References" for target in targets)


def test_markdown_only_source_participates_without_mapped_native_claims():
    docling = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\nGene *dpp* works.\n"
    )
    marker = SourceArtifact.from_text(
        "marker", "# Title\n\n## Results\n\nGene dpp works.\n"
    )
    skeletons = {
        "docling": build_document_skeleton(docling, None),
        "marker": build_document_skeleton(marker, None),
    }

    rendered, rendered_audit, events = project_native_emphasis(
        marker.text,
        _audit(marker),
        skeletons,
        {"docling": docling, "marker": marker},
    )

    assert rendered == "# Title\n\n## Results\n\nGene *dpp* works.\n"
    assert any(
        event.get("outcome") == "projected"
        and event.get("boundary") == "open"
        and event.get("native_evidence_kind") == "source_markdown"
        for event in events
    )


def test_existing_italics_and_link_markup_survive_a_non_overlapping_addition():
    docling = SourceArtifact.from_text(
        "docling", "# Title\n\n## Results\n\nGene *dpp* and *wg*.\n"
    )
    marker = SourceArtifact.from_text(
        "marker",
        "# Title\n\n## Results\n\nGene *dpp* and [wg](https://example.org/wg).\n",
    )
    skeletons = {
        "docling": build_document_skeleton(docling, None),
        "marker": build_document_skeleton(marker, None),
    }

    rendered, rendered_audit, events = project_native_emphasis(
        marker.text,
        _audit(marker),
        skeletons,
        {"docling": docling, "marker": marker},
    )

    assert rendered == (
        "# Title\n\n## Results\n\n"
        "Gene *dpp* and [*wg*](https://example.org/wg).\n"
    )
    assert any(
        event.get("reason") == "existing_final_emphasis"
        and event.get("native_evidence_kind") == "source_markdown"
        for event in events
    )
    assert sum(
        event.get("outcome") == "projected" and event.get("boundary") == "open"
        for event in events
    ) == 1


def test_disagreeing_grobid_and_docling_intervals_select_wider_evidence():
    text = "# Title\n\n## Results\n\nGene dpp works.\n"
    artifacts = {
        source: SourceArtifact.from_text(source, text)
        for source in ("grobid", "docling")
    }
    native_documents = {
        "grobid": b"<TEI xmlns='http://www.tei-c.org/ns/1.0'><teiHeader><fileDesc><titleStmt><title>Title</title></titleStmt></fileDesc></teiHeader><text><body><div><head>Results</head><p>Gene dpp works.</p></div></body></text></TEI>",
        "docling": {
            "schema_name": "DoclingDocument",
            "body": {"children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/texts/1"},
                {"$ref": "#/texts/2"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "Gene dpp works."},
            ],
        },
    }
    natives = {
        "grobid": _native(
            "grobid",
            artifacts["grobid"],
            native_documents["grobid"],
            _style("grobid", "Gene dpp works.", 5, 8),
        ),
        "docling": _native(
            "docling",
            artifacts["docling"],
            native_documents["docling"],
            _style("docling", "Gene dpp works.", 5, 14),
        ),
    }
    skeletons = {
        source: build_document_skeleton(artifacts[source], natives[source])
        for source in artifacts
    }

    rendered, audit, events = project_native_emphasis(
        text,
        _audit(artifacts["grobid"]),
        skeletons,
        artifacts,
    )

    assert rendered == text.replace("dpp works", "*dpp works*")
    assert audit != _audit(artifacts["grobid"])
    narrower_supports = [
        event
        for event in events
        if event.get("reason") == "canonical_interval_supported"
    ]
    assert {event["donor_source"] for event in narrower_supports} == {"grobid"}


def test_identical_grobid_and_docling_intervals_project_once_with_peer_support():
    text = "# Title\n\n## Results\n\nGene dpp works.\n"
    artifacts = {
        source: SourceArtifact.from_text(source, text)
        for source in ("grobid", "docling")
    }
    native_documents = {
        "grobid": b"<TEI xmlns='http://www.tei-c.org/ns/1.0'><teiHeader><fileDesc><titleStmt><title>Title</title></titleStmt></fileDesc></teiHeader><text><body><div><head>Results</head><p>Gene dpp works.</p></div></body></text></TEI>",
        "docling": {
            "schema_name": "DoclingDocument",
            "body": {"children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/texts/1"},
                {"$ref": "#/texts/2"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "Gene dpp works."},
            ],
        },
    }
    natives = {
        source: _native(
            source,
            artifacts[source],
            native_documents[source],
            _style(source, "Gene dpp works.", 5, 8),
        )
        for source in artifacts
    }
    skeletons = {
        source: build_document_skeleton(artifacts[source], natives[source])
        for source in artifacts
    }

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifacts["grobid"]),
        skeletons,
        artifacts,
    )

    assert rendered == "# Title\n\n## Results\n\nGene *dpp* works.\n"
    projected = [
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    ]
    assert len(projected) == 1
    representative = projected[0]
    assert representative["supporting_sources"] == ["docling", "grobid"]
    assert representative["support_claim_count"] == 2
    peer_source = ({"docling", "grobid"} - {representative["donor_source"]}).pop()
    assert any(
        event.get("donor_source") == peer_source
        and event.get("outcome") == "supported"
        and event.get("reason") == "canonical_interval_supported"
        and event.get("supported_projection_id")
        == representative["projection_id"]
        for event in events
    )


def test_disjoint_safe_native_style_claims_from_different_sources_both_survive():
    text = (
        "# Title\n\n## Results\n\nAlpha dpp works.\n\n"
        "Beta hh works.\n"
    )
    artifacts = {
        source: SourceArtifact.from_text(source, text)
        for source in ("grobid", "docling")
    }
    styles = {
        "grobid": _style("grobid", "Alpha dpp works.", 6, 9),
        "docling": _style("docling", "Beta hh works.", 5, 7),
    }
    natives = {
        "grobid": _native(
            "grobid",
            artifacts["grobid"],
            b"<TEI><teiHeader><titleStmt><title>Title</title></titleStmt></teiHeader>"
            b"<text><body><div><head>Results</head><p>Alpha dpp works.</p>"
            b"<p>Beta hh works.</p></div></body></text></TEI>",
            styles["grobid"],
        ),
        "docling": _native(
            "docling",
            artifacts["docling"],
            {
                "schema_name": "DoclingDocument",
                "texts": [
                    {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                    {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                    {"self_ref": "#/texts/2", "label": "text", "text": "Alpha dpp works."},
                    {"self_ref": "#/texts/3", "label": "text", "text": "Beta hh works."},
                ],
            },
            styles["docling"],
        ),
    }
    skeletons = {
        source: build_document_skeleton(artifacts[source], natives[source])
        for source in artifacts
    }

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifacts["grobid"]),
        skeletons,
        artifacts,
    )

    assert rendered == (
        "# Title\n\n## Results\n\nAlpha *dpp* works.\n\n"
        "Beta *hh* works.\n"
    )
    assert {
        event["donor_source"]
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    } == {"grobid", "docling"}


def test_two_style_lines_share_one_ordered_source_unit_without_duplicate_anchors():
    text = "# Title\n\n## Results\n\nAlpha dpp works. Beta hh works.\n"
    artifact = SourceArtifact.from_text("docling", text)
    style = _style("docling", "Alpha dpp works.", 6, 9)
    style["pages"][0]["lines"].append(
        {
            "native_id": "docling-line-2",
            "text": "Beta hh works.",
            "italic_spans": [
                {"start": 5, "end": 7, "styles": ["Times-Italic"]}
            ],
        }
    )
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": "Alpha dpp works. Beta hh works.",
                },
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )

    assert len(skeleton.native_style_occurrences) == 2
    assert rendered == "# Title\n\n## Results\n\nAlpha *dpp* works. Beta *hh* works.\n"
    projected = [
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    ]
    assert len(projected) == 2
    assert len({event["donor_spine_occurrence_id"] for event in projected}) == 1


def test_same_source_conflict_keeps_wider_and_disjoint_claims():
    text = "# Title\n\n## Results\n\nGene dpp works. Gene hh works.\n"
    artifact = SourceArtifact.from_text("docling", text)
    style = _style("docling", "Gene dpp works. Gene hh works.", 5, 8)
    style["pages"][0]["lines"].extend([
        {
            "native_id": "docling-line-overlap",
            "text": "Gene dpp works. Gene hh works.",
            "italic_spans": [
                {"start": 5, "end": 14, "styles": ["Times-Italic"]}
            ],
        },
        {
            "native_id": "docling-line-safe",
            "text": "Gene dpp works. Gene hh works.",
            "italic_spans": [
                {"start": 21, "end": 23, "styles": ["Times-Italic"]}
            ],
        },
    ])
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": "Gene dpp works. Gene hh works.",
                },
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )

    assert skeleton.mapped_native_body_emphasis_count == 3
    assert rendered == (
        "# Title\n\n## Results\n\nGene *dpp works*. Gene *hh* works.\n"
    )
    assert sum(
        event.get("reason") == "canonical_interval_supported"
        for event in events
    ) == 1
    assert sum(
        event.get("outcome") == "projected" and event.get("boundary") == "open"
        for event in events
    ) == 2


def test_identical_same_source_claims_render_once_with_support():
    text = "# Title\n\n## Results\n\nGene dpp works.\n"
    artifact = SourceArtifact.from_text("docling", text)
    style = _style("docling", "Gene dpp works.", 5, 8)
    style["pages"][0]["lines"].append({
        "native_id": "docling-line-identical-peer",
        "text": "Gene dpp works.",
        "italic_spans": [
            {"start": 5, "end": 8, "styles": ["Times-Italic"]}
        ],
    })
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "Gene dpp works."},
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )

    assert skeleton.mapped_native_body_emphasis_count == 2
    assert rendered == "# Title\n\n## Results\n\nGene *dpp* works.\n"
    projected = [
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    ]
    supported = [event for event in events if event.get("outcome") == "supported"]
    assert len(projected) == 1
    assert len(supported) == 1
    assert projected[0]["support_claim_count"] == 2
    assert supported[0]["supported_projection_id"] == projected[0]["projection_id"]


def test_unequal_cross_source_cluster_keeps_wider_member_and_safe_sibling():
    text = "# Title\n\n## Results\n\nGene dpp works.\n\nGene hh works.\n"
    artifacts = {
        source: SourceArtifact.from_text(source, text)
        for source in ("grobid", "docling")
    }
    grobid_style = _style("grobid", "Gene dpp works.", 5, 8)
    grobid_style["pages"][0]["lines"].append(
        {
            "native_id": "grobid-line-2",
            "text": "Gene hh works.",
            "italic_spans": [
                {"start": 5, "end": 7, "styles": ["Times-Italic"]}
            ],
        }
    )
    docling_style = _style("docling", "Gene dpp works.", 5, 14)
    native_documents = {
        "grobid": b"<TEI><teiHeader><titleStmt><title>Title</title></titleStmt></teiHeader>"
        b"<text><body><div><head>Results</head><p>Gene dpp works.</p>"
        b"<p>Gene hh works.</p></div></body></text></TEI>",
        "docling": {
            "schema_name": "DoclingDocument",
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "Gene dpp works."},
                {"self_ref": "#/texts/3", "label": "text", "text": "Gene hh works."},
            ],
        },
    }
    natives = {
        "grobid": _native(
            "grobid", artifacts["grobid"], native_documents["grobid"], grobid_style
        ),
        "docling": _native(
            "docling", artifacts["docling"], native_documents["docling"], docling_style
        ),
    }
    skeletons = {
        source: build_document_skeleton(artifacts[source], natives[source])
        for source in artifacts
    }

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifacts["grobid"]),
        skeletons,
        artifacts,
    )

    assert rendered == (
        "# Title\n\n## Results\n\nGene *dpp works*.\n\nGene *hh* works.\n"
    )
    narrower_supports = [
        event
        for event in events
        if event.get("reason") == "canonical_interval_supported"
    ]
    assert {event["donor_source"] for event in narrower_supports} == {"grobid"}
    assert sum(
        event.get("outcome") == "projected" and event.get("boundary") == "open"
        for event in events
    ) == 2


def test_plain_peer_is_neutral_to_a_docling_native_style_projection():
    text = "# Title\n\n## Results\n\nGene dpp works.\n"
    artifacts = {
        source: SourceArtifact.from_text(source, text)
        for source in ("grobid", "docling")
    }
    docling_native = _native(
        "docling",
        artifacts["docling"],
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [
                {"$ref": "#/texts/0"},
                {"$ref": "#/texts/1"},
                {"$ref": "#/texts/2"},
            ]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results"},
                {"self_ref": "#/texts/2", "label": "text", "text": "Gene dpp works."},
            ],
        },
        _style("docling", "Gene dpp works.", 5, 8),
    )
    skeletons = {
        "grobid": build_document_skeleton(artifacts["grobid"], None),
        "docling": build_document_skeleton(artifacts["docling"], docling_native),
    }

    rendered, _audit_result, events = project_native_emphasis(
        text,
        _audit(artifacts["grobid"]),
        skeletons,
        artifacts,
    )

    assert rendered == "# Title\n\n## Results\n\nGene *dpp* works.\n"
    projected = [
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    ]
    assert [event["donor_source"] for event in projected] == ["docling"]


def test_reference_unit_type_overrides_a_native_body_region_for_emphasis_totals():
    artifact = SourceArtifact.from_text(
        "marker",
        "## Literature Cited\n\n1. Smith Journal Name.\n",
    )
    native = _native(
        "marker",
        artifact,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/SectionHeader/0",
                        "block_type": "SectionHeader",
                        "html": "<h2>Literature Cited</h2>",
                    },
                    {
                        "id": "/page/0/Text/1",
                        "block_type": "Text",
                        "html": "<p>1. Smith <i>Journal Name</i>.</p>",
                    },
                ],
            }],
        },
    )

    skeleton = build_document_skeleton(artifact, native)
    reference = next(
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.native_emphasis_count
    )

    assert reference.unit_type == "reference"
    assert reference.region == "back"
    assert skeleton.native_body_emphasis_count == 0
    assert skeleton.native_reference_emphasis_count == 1


def test_cross_source_anchor_region_projects_one_bilateral_exact_payload():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nLeft Gene dpp right.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nPrefix. Left Gene dpp right. Suffix.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Left Gene <i>dpp</i> right.",
        after="Anchor after.",
    )
    skeletons = {
        "marker": build_document_skeleton(marker, native),
        "grobid": build_document_skeleton(target, None),
    }

    rendered, audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        skeletons,
        {"marker": marker, "grobid": target},
    )

    assert rendered == (
        "Anchor before.\n\nPrefix. Left Gene *dpp* right. Suffix.\n\n"
        "Anchor after.\n"
    )
    projected = [event for event in events if event.get("outcome") == "projected"]
    assert len(projected) == 2
    assert {event["mapping_kind"] for event in projected} == {
        "final_unit_alignment"
    }
    assert all(
            event["alignment_method"] == "final-unit-shared-character-alignment-v1"
        and event["target_emphasis_occurrence_id"]
        != event["native_emphasis_occurrence_id"]
        for event in projected
    )
    assert sum(
        entry.get("transformation") == "native_emphasis_projection"
        for entry in audit
    ) == 2


def test_cross_source_region_routes_a_weak_mappable_unit_only_to_selection():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nPreviously described (30).\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nIncubate for 30 min.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Previously described (<i>30</i>).",
        after="Anchor after.",
    )

    rendered, audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == target.text
    assert audit == _audit(target)
    assert any(
        event.get("reason") == "final_unit_pair_ambiguous"
        and event.get("style_selection_below_deterministic_floor") is True
        and event.get("style_selection_method") == "not_run"
        for event in events
    )


def test_cross_source_unit_alignment_selects_tied_repeated_payload_by_order():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nLeft Gene dpp right.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nLeft Gene dpp right. Left Gene dpp right.\n\n"
        "Anchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Left Gene <i>dpp</i> right.",
        after="Anchor after.",
    )

    rendered, audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == target.text.replace("Gene dpp", "Gene *dpp*", 1)
    assert audit != _audit(target)
    assert any(event.get("outcome") == "projected" for event in events)


def test_cross_source_unit_alignment_leaves_ambiguous_block_unresolved_without_selector():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nGene dpp.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nGene dpp.\n\nGene dpp.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Gene <i>dpp</i>.",
        after="Anchor after.",
    )

    rendered, audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == target.text
    assert audit == _audit(target)
    declines = [event for event in events if event.get("outcome") == "declined"]
    assert len(declines) == 1
    assert declines[0]["reason"] == "final_unit_pair_ambiguous"
    assert declines[0]["unit_pair_ambiguous"] is True
    assert len(declines[0]["style_selection_candidate_ids"]) == 2
    assert declines[0]["style_selection_method"] == "not_run"


def test_cross_source_unit_alignment_uses_only_a_numbered_existing_target_choice():
    marker = SourceArtifact.from_text(
        "marker", "Anchor before.\n\nGene dpp.\n\nAnchor after.\n"
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nGene dpp.\n\nGene dpp.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Gene <i>dpp</i>.",
        after="Anchor after.",
    )
    calls = []

    def choose_first_target(*, reason, baseline_id, choices):
        calls.append((reason, baseline_id, choices))
        return {
            "selected_candidate_id": choices[1]["candidate_id"],
            "request_sha256": "a" * 64,
            "response_choice": 1,
            "model": "gpt-5.6-sol",
            "reasoning_effort": "high",
        }

    rendered, rendered_audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
        style_selection_resolver=choose_first_target,
    )

    assert rendered == target.text.replace("Gene dpp", "Gene *dpp*", 1)
    assert len(calls) == 1
    assert calls[0][1] == calls[0][2][0]["candidate_id"]
    assert all("display" in choice for choice in calls[0][2])
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["model_selected_target"] is True
    assert projected["style_selection_method"] == "sol_numbered_choice"
    assert projected["style_selection_request_sha256"] == "a" * 64
    assert projected["style_selection_response_choice"] == 1
    recorded = {
        projected["style_selection_id"]: {
            key: value
            for key, value in projected.items()
            if key == "unit_pair_ambiguous"
            or key.startswith("style_selection_")
            or key == "style_selected_candidate_id"
            or key == "model_selected_target"
        }
    }
    replayed, replayed_audit, replayed_events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
        recorded_style_selections=recorded,
    )
    assert (replayed, replayed_audit, replayed_events) == (
        rendered,
        rendered_audit,
        events,
    )


def test_published_unit_alignment_preserves_partial_token_boundary():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nNtn4-dependent signaling.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nNtn4-dependent signaling.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="<i>Ntn</i>4-dependent signaling.",
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == (
        "Anchor before.\n\n*Ntn*4-dependent signaling.\n\nAnchor after.\n"
    )
    assert any(
        event.get("alignment_method") == "final-unit-shared-character-alignment-v1"
        and event.get("outcome") == "projected"
        for event in events
    )


def test_published_unit_alignment_crosses_entity_tokenization_without_text_edit():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nResults with p < 0.05 were significant.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "docling",
        "Anchor before.\n\nResults with p &lt; 0.05 were significant.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Results with <i>p</i> &lt; 0.05 were significant.",
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "docling": build_document_skeleton(target, None),
        },
        {"marker": marker, "docling": target},
    )

    assert rendered == (
        "Anchor before.\n\nResults with *p* &lt; 0.05 were significant.\n\n"
        "Anchor after.\n"
    )
    assert any(
        event.get("alignment_method") == "final-unit-shared-character-alignment-v1"
        and event.get("outcome") == "projected"
        for event in events
    )


def test_published_caption_alignment_maps_ordered_statistical_p_claims():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nFig. 1 Results. *P<0.05, **P<0.01, ***P<0.001.\n\n"
        "Anchor after.\n",
    )
    target = SourceArtifact.from_text(
        "docling",
        "Anchor before.\n\nFig. 1 Results. * P &lt; 0.05, ** P &lt; 0.01, "
        "*** P &lt; 0.001.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html=(
            "Fig. 1 Results. *<i>P</i>&lt;0.05, **<i>P</i>&lt;0.01, "
            "***<i>P</i>&lt;0.001."
        ),
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "docling": build_document_skeleton(target, None),
        },
        {"marker": marker, "docling": target},
    )

    assert rendered == (
        "Anchor before.\n\nFig. 1 Results. * *P* &lt; 0.05, ** *P* &lt; "
        "0.01, *** *P* &lt; 0.001.\n\nAnchor after.\n"
    )
    projected = [
        event
        for event in events
        if event.get("alignment_method") == "final-unit-shared-character-alignment-v1"
        and event.get("outcome") == "projected"
        and event.get("boundary") == "open"
    ]
    assert len(projected) == 3


def test_style_projection_does_not_use_donor_unit_type_as_a_veto():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nResults. Gene dpp responds to treatment.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "docling",
        "Anchor before.\n\nFig. 1. Results. Gene dpp responds to treatment.\n\n"
        "Anchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Results. Gene <i>dpp</i> responds to treatment.",
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "docling": build_document_skeleton(target, None),
        },
        {"marker": marker, "docling": target},
    )

    assert "Fig. 1. Results. Gene *dpp* responds to treatment." in rendered
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["donor_unit_type"] == "paragraph"
    assert projected["target_unit_type"] == "figure_caption"


def test_published_paragraph_alignment_maps_the_ordered_second_p():
    marker_text = (
        "Anchor before.\n\nBackground p = 0.2. Differences were significant "
        "(p < 0.05 to p < 0.001; Figure 3). Tail p = 0.4.\n\nAnchor after.\n"
    )
    target_text = marker_text.replace(" < ", " &lt; ")
    marker = SourceArtifact.from_text("marker", marker_text)
    target = SourceArtifact.from_text("docling", target_text)
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html=(
            "Background p = 0.2. Differences were significant "
            "(p &lt; 0.05 to <i>p</i> &lt; 0.001; Figure 3). Tail p = 0.4."
        ),
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "docling": build_document_skeleton(target, None),
        },
        {"marker": marker, "docling": target},
    )

    assert "p &lt; 0.05 to *p* &lt; 0.001" in rendered
    assert rendered.replace("*p*", "p") == target.text
    assert any(
        event.get("alignment_method") == "final-unit-shared-character-alignment-v1"
        and event.get("outcome") == "projected"
        for event in events
    )


def test_published_character_alignment_expands_ocr_fragment_to_target_tokens():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nPseudomonas fuores cens grew.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "docling",
        "Anchor before.\n\nPseudomonas fluorescens grew.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="<i>Pseudomonas fuores</i> cens grew.",
        after="Anchor after.",
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "docling": build_document_skeleton(target, None),
        },
        {"marker": marker, "docling": target},
    )

    assert "*Pseudomonas fluorescens* grew" in rendered
    assert any(
        event.get("alignment_method")
        == "final-unit-shared-character-alignment-v1"
        and event.get("outcome") == "projected"
        for event in events
    )


def test_rejected_all_optimal_n_counterexample_remains_declined_without_a2():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\none-way ANOVA, n > 4.\n\nAnchor after.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\n4.0 plus or minus 2.3-fold lower, n = 3 transduction.\n\n"
        "Anchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="one-way ANOVA, <i>n</i> &gt; 4.",
        after="Anchor after.",
    )

    rendered, audit, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == target.text
    assert audit == _audit(target)
    assert any(
        event.get("reason") == "final_unit_pair_unavailable"
        for event in events
    )


def test_identical_same_source_support_does_not_discard_separate_projection():
    marker = SourceArtifact.from_text(
        "marker",
        (
            "Anchor before.\n\nLeft Akkermansia right.\n\n"
            "Left muciniphila right.\n\nLeft muciniphila right.\n\n"
            "Anchor after.\n"
        ),
    )
    target = SourceArtifact.from_text(
        "grobid",
        (
            "Anchor before.\n\nLeft Akkermansia right; "
            "Left muciniphila right.\n\nAnchor after.\n"
        ),
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": f"/page/0/Text/{index}",
                        "block_type": "Text",
                        "html": f"<p>{html}</p>",
                    }
                    for index, html in enumerate(
                        (
                            "Anchor before.",
                            "Left <i>Akkermansia</i> right.",
                            "Left <i>muciniphila</i> right.",
                            "Left <i>muciniphila</i> right.",
                            "Anchor after.",
                        )
                    )
                ],
            }],
        },
    )

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
    )

    assert rendered == (
        "Anchor before.\n\nLeft *Akkermansia* right; "
        "Left *muciniphila* right.\n\nAnchor after.\n"
    )
    assert sum(
        event.get("outcome") == "projected" and event.get("boundary") == "open"
        for event in events
    ) == 2
    assert sum(
        event.get("outcome") == "declined"
        and event.get("reason") == "final_unit_pair_ambiguous"
        for event in events
    ) == 1


def test_model_selected_adjacent_donors_may_share_one_final_unit():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor.\n\nLeft one right.\n\nLeft two right.\n\nEnd.\n",
    )
    target = SourceArtifact.from_text(
        "grobid",
        "Anchor.\n\nLeft one right; Left two right.\n\nEnd.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": f"/page/0/Text/{index}",
                        "block_type": "Text",
                        "html": f"<p>{html}</p>",
                    }
                    for index, html in enumerate((
                        "Anchor.",
                        "Left <i>one</i> right.",
                        "Left <i>two</i> right.",
                        "End.",
                    ))
                ],
            }],
        },
    )

    def choose_target(*, baseline_id, choices, **_kwargs):
        selected = next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )
        return selected

    rendered, _audit_result, events = project_native_emphasis(
        target.text,
        _audit(target),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(target, None),
        },
        {"marker": marker, "grobid": target},
        style_selection_resolver=choose_target,
    )

    assert "Left *one* right; Left *two* right." in rendered
    assert not any(
        event.get("reason") == "model_selection_non_monotone"
        for event in events
    )


@pytest.mark.parametrize(
    ("source", "native_value"),
    [
        (
            "docling",
            {
                "schema_name": "DoclingDocument",
                "texts": [
                    {"self_ref": "#/texts/0", "label": "title", "text": "Title"},
                    {"self_ref": "#/texts/1", "label": "section_header", "text": "References"},
                    {
                        "self_ref": "#/texts/2",
                        "label": "reference",
                        "text": "Journal Name",
                        "formatting": {"italic": True},
                    },
                ],
            },
        ),
        (
            "marker",
            {
                "block_type": "Document",
                "children": [{
                    "block_type": "Page",
                    "children": [
                        {"id": "/page/0/Title/0", "block_type": "Title", "html": "<h1>Title</h1>"},
                        {"id": "/page/0/SectionHeader/1", "block_type": "SectionHeader", "html": "<h2>References</h2>"},
                        {"id": "/page/0/Reference/2", "block_type": "Reference", "html": "<p><i>Journal Name</i></p>"},
                    ],
                }],
            },
        ),
    ],
)
def test_native_reference_italics_do_not_enter_the_body_denominator(
    source, native_value
):
    artifact = SourceArtifact.from_text(
        source,
        "# Title\n\n## References\n\n*Journal Name*\n",
    )
    skeleton = build_document_skeleton(
        artifact, _native(source, artifact, native_value)
    )

    assert skeleton.native_body_emphasis_count == 0
    assert skeleton.mapped_native_body_emphasis_count == 0
    assert skeleton.native_reference_emphasis_count == 1
    assert skeleton.mapped_native_reference_emphasis_count == 1


def test_unproved_late_h1_becomes_titleless_warning_shape():
    artifact = SourceArtifact.from_text(
        "marker",
        "## Front matter\n\n# A body subsection\n\nBody.\n",
    )

    skeleton = build_document_skeleton(artifact, native=None)
    rendered, _audit_result, _events = render_document_skeleton(
        artifact.text, _audit(artifact), skeleton
    )

    assert skeleton.title_proven is False
    assert skeleton.findings == ("native_structure_unavailable",)
    assert rendered == "## Front matter\n\n## A body subsection\n\nBody.\n"


def test_role_slot_renderer_promotes_one_peer_proved_title_orders_back_matter_and_numbers_references():
    docling = SourceArtifact.from_text(
        "docling",
        (
            "## REVIEW\n\n## Proven title\n\n## Results\n\nBody.\n\n"
            "## References\n\n- Alpha et al. (2024). One.\n"
            "- Beta et al. (2025). Two.\n\n"
            "## Acknowledgments\n\nThanks.\n"
        ),
    )
    grobid = SourceArtifact.from_text(
        "grobid",
        "# Proven title\n\n## Results\n\nBody.\n",
    )
    grobid_native = _native(
        "grobid",
        grobid,
        b"""<TEI><teiHeader><titleStmt><title>Proven title</title></titleStmt>
        </teiHeader><text><body><div><head>Results</head><p>Body.</p></div>
        </body></text></TEI>""",
    )
    selected = build_document_skeleton(docling, None)
    peer = build_document_skeleton(grobid, grobid_native)
    docling_title = next(
        unit
        for unit in scan_structural_units(docling)
        if unit.unit_type == "heading" and "Proven title" in docling.raw_utf8[unit.byte_start:unit.byte_end].decode()
    )
    grobid_title = next(
        unit
        for unit in scan_structural_units(grobid)
        if unit.unit_type == "heading" and "Proven title" in grobid.raw_utf8[unit.byte_start:unit.byte_end].decode()
    )
    decision_trace = ({
        "selected_candidate_ids": ["docling-title"],
        "baseline_candidate_id": "docling-title",
        "candidates": [
            {
                "candidate_id": "docling-title",
                "candidate_type": "heading",
                "source": "docling",
                "artifact_digest": docling.digest,
                "source_byte_start": docling_title.byte_start,
                "source_byte_end": docling_title.byte_end,
                "structural_unit_id": "aligned-title",
            },
            {
                "candidate_id": "grobid-title",
                "candidate_type": "heading",
                "source": "grobid",
                "artifact_digest": grobid.digest,
                "source_byte_start": grobid_title.byte_start,
                "source_byte_end": grobid_title.byte_end,
                "structural_unit_id": "aligned-title",
            },
        ],
    },)
    rendered, audit, events = render_document_skeleton(
        docling.text,
        _audit_with_heading_candidate(docling, "Proven title", "docling-title"),
        selected,
        decision_trace=decision_trace,
    )

    rendered, audit, role_events = render_document_role_slots(
        rendered,
        audit,
        selected,
        {"docling": selected, "grobid": peer},
        decision_trace=decision_trace,
    )

    assert rendered.startswith("# Proven title\n\n## REVIEW")
    assert rendered.index("## Acknowledgments") < rendered.index("## References")
    assert "1. Alpha et al. (2024). One." in rendered
    assert "2. Beta et al. (2025). Two." in rendered
    assert rendered.count("Proven title") == 1
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())
    _validate_audit(rendered.encode(), audit, {"docling": docling})
    assert events or role_events


def _title_choice_receipt(selected_id, *, choice=1):
    return {
        "selected_candidate_id": selected_id,
        "request_sha256": "a" * 64,
        "response_choice": choice,
        "model": "gpt-5.6-sol",
        "reasoning_effort": "high",
    }


def test_model_title_choice_moves_one_existing_heading_to_reader_visible_byte_zero():
    docling = SourceArtifact.from_text(
        "docling",
        (
            "Published in final edited form.\n\n"
            "## Research Article\n\n"
            "## A source-backed scientific title\n\n"
            "## Abstract\n\nSummary.\n\n## Results\n\nBody.\n"
        ),
    )
    grobid = SourceArtifact.from_text(
        "grobid",
        "# A source-backed scientific title\n\n## Abstract\n\nSummary.\n",
    )
    selected = build_document_skeleton(docling, None)
    peer = build_document_skeleton(
        grobid,
        _native(
            "grobid",
            grobid,
            b"<TEI><teiHeader><titleStmt><title>A source-backed scientific title</title>"
            b"</titleStmt></teiHeader><text><body/></text></TEI>",
        ),
    )
    calls = []

    def choose_title(**kwargs):
        calls.append(kwargs)
        selected_choice = next(
            choice
            for choice in kwargs["choices"]
            if choice.get("heading_ordinals") == [2]
        )
        return _title_choice_receipt(selected_choice["candidate_id"], choice=2)

    rendered, audit, events = render_document_role_slots(
        docling.text,
        _audit(docling),
        selected,
        {"docling": selected, "grobid": peer},
        artifacts={"docling": docling, "grobid": grobid},
        title_selection_resolver=choose_title,
    )

    from agr_abc_document_parsers import read_markdown

    assert rendered.startswith("# A source-backed scientific title\n\n")
    assert "Published in final edited form." in rendered
    assert read_markdown(rendered).title == "A source-backed scientific title"
    assert len(calls) == 1
    assert any(
        event.get("operation") == "alliance_model_title_selection"
        and event.get("outcome") == "selected"
        for event in events
    )
    assert not any(
        event.get("operation") == "alliance_role_binding_unresolved"
        for event in events
    )
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())

    rerendered, rerendered_audit, _events = render_document_role_slots(
        rendered,
        audit,
        selected,
        {"docling": selected, "grobid": peer},
        artifacts={"docling": docling, "grobid": grobid},
        title_selection_resolver=choose_title,
    )
    assert rerendered == rendered
    assert rerendered_audit == audit
    assert len(calls) == 1


def test_model_title_choice_joins_only_existing_adjacent_title_headings():
    docling = SourceArtifact.from_text(
        "docling",
        (
            "Copyright notice.\n\n"
            "## Meeting Report\n\n"
            "## Review of transcriptional mechanisms\n\n"
            "## Taos symposium, February 1998\n\n"
            "## Abstract\n\nSummary.\n\n## Results\n\nBody.\n"
        ),
    )
    selected = build_document_skeleton(docling, None)

    def choose_composite(**kwargs):
        selected_choice = next(
            choice
            for choice in kwargs["choices"]
            if choice.get("heading_ordinals") == [2, 3]
        )
        return _title_choice_receipt(selected_choice["candidate_id"], choice=3)

    rendered, audit, events = render_document_role_slots(
        docling.text,
        _audit(docling),
        selected,
        {"docling": selected},
        artifacts={"docling": docling},
        title_selection_resolver=choose_composite,
    )

    from agr_abc_document_parsers import read_markdown

    expected = "Review of transcriptional mechanisms Taos symposium, February 1998"
    assert rendered.startswith(f"# {expected}\n\n")
    assert read_markdown(rendered).title == expected
    assert rendered.count("Review of transcriptional mechanisms") == 1
    assert any(
        event.get("operation") == "alliance_title_composite_join"
        for event in events
    )
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())


def test_model_title_none_retains_titleless_output_and_unresolved_receipt():
    docling = SourceArtifact.from_text(
        "docling",
        "## Research Article\n\n## Results\n\nBody.\n",
    )
    grobid = SourceArtifact.from_text("grobid", "# Unknown title\n\nBody.\n")
    selected = build_document_skeleton(docling, None)
    peer = build_document_skeleton(
        grobid,
        _native(
            "grobid",
            grobid,
            b"<TEI><teiHeader><titleStmt><title>Unknown title</title>"
            b"</titleStmt></teiHeader><text><body/></text></TEI>",
        ),
    )

    rendered, _audit_result, events = render_document_role_slots(
        docling.text,
        _audit(docling),
        selected,
        {"docling": selected, "grobid": peer},
        artifacts={"docling": docling, "grobid": grobid},
        title_selection_resolver=lambda **kwargs: _title_choice_receipt(
            kwargs["baseline_id"], choice=0
        ),
    )

    assert rendered.startswith("## Research Article")
    assert any(
        event.get("operation") == "alliance_model_title_selection"
        and event.get("outcome") == "none"
        for event in events
    )
    assert any(
        event.get("operation") == "alliance_role_binding_unresolved"
        for event in events
    )


def test_role_slot_renderer_does_not_reorder_unbound_semantic_label():
    docling = SourceArtifact.from_text(
        "docling",
        "## Results\n\nBody.\n\n## References\n\nNot a proved bibliography container.\n",
    )
    selected = build_document_skeleton(docling, None)
    audit = _audit_with_heading_candidate(docling, "References", "unknown-heading")
    references_entry = next(
        entry for entry in audit if entry.get("candidate_id") == "unknown-heading"
    )
    references_entry.update({
        "source": "marker",
        "artifact_digest": "0" * 64,
    })

    rendered, _audit_result, events = render_document_role_slots(
        docling.text,
        audit,
        selected,
        {"docling": selected},
    )

    assert rendered.index("## Results") < rendered.index("## References")
    assert any(
        event.get("operation") == "alliance_role_binding_unresolved"
        for event in events
    )


def _marker_bibliography_skeleton(text):
    artifact = SourceArtifact.from_text("marker", text)
    children = [
        {"id": "title", "block_type": "Title", "html": "<h1>Title</h1>"},
        {
            "id": "results-heading",
            "block_type": "SectionHeader",
            "html": "<h2>Results</h2>",
        },
        {"id": "body", "block_type": "Text", "html": "<p>Body.</p>"},
        {
            "id": "references-heading",
            "block_type": "SectionHeader",
            "html": "<h2>References</h2>",
        },
        {
            "id": "reference-1",
            "block_type": "Reference",
            "html": "<p>1. Alpha et al. (2024). One.</p>",
        },
        {
            "id": "figure-1",
            "block_type": "Caption",
            "html": "<p>Figure 1. Reader-visible caption.</p>",
        },
    ]
    native = _native(
        "marker",
        artifact,
        {
            "block_type": "Document",
            "children": [{"block_type": "Page", "children": children}],
        },
    )
    return artifact, build_document_skeleton(artifact, native)


@pytest.mark.parametrize(
    ("text", "boundary_operation", "heading_operation", "heading_bytes"),
    [
        (
            "# Title\n\n## Results\n\nBody.\n"
            "1. Alpha et al. (2024). One.\n\n"
            "## Discussion\n\nLater.\n",
            "alliance_bibliography_heading_boundary",
            "alliance_bibliography_heading_insert",
            b"## References\n\n",
        ),
        (
            "# Title\n\n## Results\n\nBody.\n"
            "**Figure 1.** Reader-visible caption.\n\n"
            "## References\n\n1. Alpha et al. (2024). One.\n",
            "alliance_figure_legend_heading_boundary",
            "alliance_figure_legend_heading_insert",
            b"## Figure Legends\n\n",
        ),
    ],
)
def test_inserted_role_heading_keeps_left_boundary_and_content_atoms_complete(
    text,
    boundary_operation,
    heading_operation,
    heading_bytes,
):
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, audit, events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    raw = rendered.encode()
    boundary = next(
        entry for entry in audit
        if entry.get("transformation") == boundary_operation
    )
    heading = next(
        entry for entry in audit
        if entry.get("transformation") == heading_operation
    )
    assert raw[boundary["output_byte_start"]:boundary["output_byte_end"]] == b"\n"
    assert raw[heading["output_byte_start"]:heading["output_byte_end"]] == heading_bytes
    assert boundary["output_byte_end"] == heading["output_byte_start"]
    emitted_ids = {
        event["transformation_id"]
        for event in events
        if event.get("operation") in {boundary_operation, heading_operation}
    }
    assert emitted_ids == {
        boundary["transformation_id"],
        heading["transformation_id"],
    }
    _validate_audit(raw, audit, {"marker": artifact})


def test_role_slot_renderer_moves_native_nonreferences_before_final_bibliography():
    text = (
        "# Title\n\n## Results\n\nBody.\n\n## References\n\n"
        "1. Alpha et al. (2024). One.\n\n"
        "**Figure 1.** Reader-visible caption.\n\n"
        "| Gene | Value |\n|---|---|\n| dpp | 1 |\n"
    )
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, audit, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import read_markdown

    document = read_markdown(rendered)
    assert rendered.count("## References") == 1
    assert rendered.count("## Figure Legends") == 1
    assert rendered.rindex("## References") > rendered.index("Reader-visible caption")
    assert rendered.rindex("## References") > rendered.index("| Gene | Value |")
    assert len(document.references) == 1
    assert sum(len(section.tables) for section in document.sections) == 1
    assert any("Reader-visible caption" in figure.caption for figure in document.figures)
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())


@pytest.mark.parametrize(
    "marker",
    [
        "",
        "## Reference\n\n",
        "## References\n\n## References\n\n",
        "## Results\n\nBody.## References\n\n",
    ],
)
def test_role_slot_renderer_canonicalizes_proved_bibliography_heading(marker):
    text = (
        "# Title\n\n## Results\n\nBody.\n\n"
        + marker
        + "1. Alpha et al. (2024). One.\n"
    )
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, _audit_result, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import read_markdown

    assert rendered.count("## References") == 1
    assert rendered.rstrip().endswith("1. Alpha et al. (2024). One.")
    assert len(read_markdown(rendered).references) == 1


def test_role_slot_renderer_emits_body_figures_in_reader_round_trip_form():
    text = (
        "# Title\n\n## Results\n\nBody.\n\n"
        "**Figure 1. A whole-bold caption.**\n\n"
        "Figure 2. A plain caption.\n\n"
        "## References\n\n1. Alpha et al. (2024). One.\n"
    )
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, audit, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import emit_markdown, read_markdown

    document = read_markdown(rendered)
    reread = emit_markdown(document)
    assert rendered.count("## Figure Legends") == 1
    assert rendered.index("## Figure Legends") < rendered.index("## References")
    assert [figure.label.rstrip(".") for figure in document.figures] == [
        "Figure 1",
        "Figure 2",
    ]
    assert [figure.caption.strip() for figure in document.figures] == [
        "A whole-bold caption.",
        "A plain caption.",
    ]
    assert "A whole-bold caption." in reread
    assert "A plain caption." in reread
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())


def test_role_slot_renderer_splits_and_numbers_proved_author_year_references():
    text = (
        "# Title\n\n## Results\n\nBody.\n\n## References\n\n"
        "1. Alpha et al. (2024). One.\n"
        "Beta et al. (2025). Two.\n"
        "2. Gamma et al. (2026). Three.\n"
    )
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, _audit_result, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import read_markdown

    assert "1. Alpha et al. (2024). One.\n\n" in rendered
    assert "2. Beta et al. (2025). Two.\n\n" in rendered
    assert "3. Gamma et al. (2026). Three." in rendered
    assert len(read_markdown(rendered).references) == 3


def test_role_slot_renderer_converts_reference_footnote_records_to_numbered_entries():
    text = (
        "# Title\n\n## Results\n\nBody.\n\n## References\n\n"
        "[^1]: First retained record.\n"
        "[^2]: Second retained record.\n"
    )
    artifact, skeleton = _marker_bibliography_skeleton(text)

    rendered, _audit_result, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import emit_markdown, read_markdown

    document = read_markdown(rendered)
    assert "1. First retained record.\n\n2. Second retained record." in rendered
    assert len(document.references) == 2
    assert "First retained record." in emit_markdown(document)
    assert "Second retained record." in emit_markdown(document)


def test_role_slot_renderer_normalizes_malformed_table_label_emphasis():
    text = (
        "# Title\n\n## Results\n\n"
        "| Gene | Value |\n|---|---|\n| dpp | 1 |\n\n"
        "***TABLE 1.** Result* in *flies*.\n"
    )
    artifact = SourceArtifact.from_text("marker", text)
    skeleton = build_document_skeleton(artifact, None)

    rendered, _audit_result, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import emit_markdown, read_markdown

    document = read_markdown(rendered)
    assert "**TABLE 1.** Result* in *flies*." in rendered
    assert len(document.sections[0].tables) == 1
    reread = emit_markdown(document)
    assert reread.index("| Gene | Value |") < reread.index("**TABLE 1.**")


def test_positive_style_projection_preserves_table_label_schema_boundary():
    donor = SourceArtifact.from_text(
        "marker",
        "# Article\n\n## Results\n\nTABLE 1. Result in flies.\n",
    )
    final = SourceArtifact.from_text(
        "grobid",
        "# Article\n\n## Results\n\n**TABLE 1.** Result in flies.\n",
    )
    skeleton = build_document_skeleton(donor, None)
    paragraph = next(
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.unit_type == "paragraph"
    )
    span = NativeEmphasisSpan(
        occurrence_id="b" * 64,
        visible_start=0,
        visible_end=len("TABLE 1. Result"),
    )
    styled_paragraph = replace(
        paragraph,
        native_emphasis_occurrence_ids=(span.occurrence_id,),
        native_visible_text="TABLE 1. Result in flies.",
        native_emphasis_spans=(span,),
    )
    skeleton = replace(
        skeleton,
        occurrences=tuple(
            styled_paragraph if occurrence is paragraph else occurrence
            for occurrence in skeleton.occurrences
        ),
        native_body_emphasis_count=1,
        mapped_native_body_emphasis_count=1,
    )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": skeleton},
        {"marker": donor},
    )

    assert rendered == (
        "# Article\n\n## Results\n\n**TABLE 1.** *Result* in flies.\n"
    )
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected"
        and event.get("boundary") == "open"
    )
    assert projected["boundary_candidate"] == "exact_table_caption_body"
    assert projected["target_visible_start"] == len("TABLE 1. ")
    assert projected["target_visible_end"] == len("TABLE 1. Result")


def test_role_slot_renderer_separates_heading_attached_to_table_row():
    text = (
        "# Article\n\n## Results\n\n"
        "| Gene | Value |\n|---|---|\n"
        "| dpp | 1 |## Acknowledgments\n\nThanks.\n"
    )
    artifact = SourceArtifact.from_text("marker", text)
    skeleton = build_document_skeleton(artifact, None)

    rendered, audit, events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
    )

    from agr_abc_document_parsers import validate_markdown

    assert "| dpp | 1 |\n\n## Acknowledgments\n\nThanks." in rendered
    assert "S08" not in {
        warning.rule_id for warning in validate_markdown(rendered).warnings
    }
    assert any(
        event.get("operation") == "alliance_table_heading_boundary"
        and event.get("audit_span_emitted") is True
        for event in events
    )
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"]
        for entry in audit
    ) == len(rendered.encode("utf-8"))


def test_role_slot_renderer_normalizes_bounded_alliance_front_matter_markers():
    text = (
        "# Title\n\nReview\n\n"
        "Author One <sup>1</sup>, Author Two <sup>2</sup>\n\n"
        "- 1 First affiliation\n- 2 Second affiliation\n"
        "**ORCIDs:** Author One (0000-0002-5530-5341)\n\n"
        "Abstract: Summary text.\n\n"
        "**Keywords:** one, two\n\n## Introduction\n\nBody.\n"
    )
    artifact = SourceArtifact.from_text("marker", text)
    skeleton = build_document_skeleton(artifact, None)

    rendered, audit, _events = render_document_role_slots(
        text,
        _audit(artifact),
        skeleton,
        {"marker": skeleton},
        artifacts={"marker": artifact},
        title_selection_resolver=lambda **_kwargs: None,
    )

    from agr_abc_document_parsers import read_markdown

    document = read_markdown(rendered)
    assert "**Categories:** Review" in rendered
    assert "1. First affiliation\n2. Second affiliation" in rendered
    assert "https://orcid.org/0000-0002-5530-5341" in rendered
    assert "## Abstract\n\nSummary text." in rendered
    assert document.categories == ["Review"]
    assert len(document.authors) == 2
    assert [author.affiliations for author in document.authors] == [
        ["First affiliation"],
        ["Second affiliation"],
    ]
    assert document.keywords == ["one", "two"]
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())


def test_transformation_receipts_reconcile_exact_surviving_heading_occurrence():
    docling = SourceArtifact.from_text(
        "docling",
        "# Front matter\n\n# Proven title\n\n## Results\n\nBody.\n",
    )
    grobid = SourceArtifact.from_text(
        "grobid",
        "# Proven title\n\n## Results\n\nBody.\n",
    )
    selected = build_document_skeleton(docling, None)
    peer = build_document_skeleton(
        grobid,
        _native(
            "grobid",
            grobid,
            b"""<TEI><teiHeader><titleStmt><title>Proven title</title></titleStmt>
            </teiHeader><text><body><div><head>Results</head><p>Body.</p></div>
            </body></text></TEI>""",
        ),
    )
    docling_title = next(
        unit
        for unit in scan_structural_units(docling)
        if unit.unit_type == "heading"
        and "Proven title" in docling.raw_utf8[unit.byte_start:unit.byte_end].decode()
    )
    grobid_title = next(
        unit
        for unit in scan_structural_units(grobid)
        if unit.unit_type == "heading"
        and "Proven title" in grobid.raw_utf8[unit.byte_start:unit.byte_end].decode()
    )
    decision_trace = ({
        "selected_candidate_ids": ["docling-second-title"],
        "baseline_candidate_id": "docling-second-title",
        "candidates": [
            {
                "candidate_id": "docling-second-title",
                "candidate_type": "heading",
                "source": "docling",
                "artifact_digest": docling.digest,
                "source_byte_start": docling_title.byte_start,
                "source_byte_end": docling_title.byte_end,
                "structural_unit_id": "aligned-second-title",
            },
            {
                "candidate_id": "grobid-title",
                "candidate_type": "heading",
                "source": "grobid",
                "artifact_digest": grobid.digest,
                "source_byte_start": grobid_title.byte_start,
                "source_byte_end": grobid_title.byte_end,
                "structural_unit_id": "aligned-second-title",
            },
        ],
    },)

    rendered, audit, skeleton_events = render_document_skeleton(
        docling.text,
        _audit_with_heading_candidate(
            docling, "Proven title", "docling-second-title"
        ),
        selected,
        decision_trace=decision_trace,
        force_titleless=True,
    )
    rendered, audit, role_events = render_document_role_slots(
        rendered,
        audit,
        selected,
        {"grobid": peer},
        decision_trace=decision_trace,
    )
    events = reconcile_document_transformations(
        audit, [*skeleton_events, *role_events]
    )
    demotions = [
        event
        for event in events
        if event.get("operation") == "selected_document_skeleton"
    ]

    assert rendered.startswith("# Proven title\n\n## Front matter")
    assert demotions[0]["heading_ordinal"] == 1
    assert demotions[0]["audit_span_emitted"] is True
    assert demotions[1]["heading_ordinal"] == 2
    assert demotions[1]["audit_span_emitted"] is False
    assert demotions[1]["audit_span_superseded"] is True
    final_ids = {
        entry.get("transformation_id")
        for entry in audit
        if entry.get("transformation_id")
    }
    assert demotions[0]["transformation_id"] in final_ids
    assert demotions[1]["transformation_id"] not in final_ids


def test_role_slot_renderer_does_not_promote_duplicate_title_occurrences():
    docling = SourceArtifact.from_text(
        "docling",
        "## Proven title\n\nBody.\n\n## Proven title\n\nMore body.\n",
    )
    grobid = SourceArtifact.from_text("grobid", "# Proven title\n\nBody.\n")
    peer = build_document_skeleton(
        grobid,
        _native(
            "grobid",
            grobid,
            b"""<TEI><teiHeader><titleStmt><title>Proven title</title></titleStmt>
            </teiHeader><text><body><p>Body.</p></body></text></TEI>""",
        ),
    )
    selected = build_document_skeleton(docling, None)

    rendered, audit, _events = render_document_role_slots(
        docling.text,
        _audit(docling),
        selected,
        {"docling": selected, "grobid": peer},
    )

    assert rendered.count("## Proven title") == 2
    assert "# Proven title" not in rendered.replace("## Proven title", "")
    assert sum(
        entry["output_byte_end"] - entry["output_byte_start"] for entry in audit
    ) == len(rendered.encode())


def test_same_heading_count_with_changed_occurrence_cannot_receive_title_role():
    artifact = SourceArtifact.from_text(
        "grobid",
        "# Proven title\n\n## Results\n\nBody.\n",
    )
    native = _native(
        "grobid",
        artifact,
        b"""<TEI><teiHeader><titleStmt><title>Proven title</title></titleStmt>
        </teiHeader><text><body><div><head>Results</head></div></body></text></TEI>""",
    )
    skeleton = build_document_skeleton(artifact, native)
    changed = "# Bogus title!\n\n## Results\n\nBody.\n"

    rendered, _audit_result, events = render_document_skeleton(
        changed,
        _audit(artifact),
        skeleton,
    )

    assert rendered.startswith("## Bogus title!")
    assert all(event["render_mode"] == "safe_titleless" for event in events)
    assert all(event["reason"] == "occurrence_binding_mismatch" for event in events)


def test_selected_peer_heading_in_exact_aligned_slot_receives_skeleton_role():
    artifact = SourceArtifact.from_text(
        "grobid",
        "# Proven title\n\nBody.\n",
    )
    native = _native(
        "grobid",
        artifact,
        b"""<TEI><teiHeader><titleStmt><title>Proven title</title></titleStmt>
        </teiHeader><text><body/></text></TEI>""",
    )
    skeleton = build_document_skeleton(artifact, native)
    peer = SourceArtifact.from_text("marker", "# Peer heading\n\nBody.\n")
    shared_unit_id = "baseline-unit-0000"
    baseline_candidate_id = "region-0000-grobid"
    peer_candidate_id = "region-0000-marker"
    audit = [{
        "output_byte_start": 0,
        "output_byte_end": len(peer.raw_utf8),
        "source": "marker",
        "artifact_digest": peer.digest,
        "source_byte_start": 0,
        "source_byte_end": len(peer.raw_utf8),
        "candidate_id": peer_candidate_id,
        "region_id": "region-0000",
        "decision_method": "model_selected",
    }]
    trace = ({
        "baseline_candidate_id": baseline_candidate_id,
        "selected_candidate_ids": [peer_candidate_id],
        "candidates": [
            {
                "candidate_id": baseline_candidate_id,
                "candidate_type": "heading",
                "source": "grobid",
                "artifact_digest": artifact.digest,
                "source_byte_start": skeleton.headings[0].source_byte_start,
                "source_byte_end": skeleton.headings[0].source_byte_end,
                "structural_unit_id": shared_unit_id,
            },
            {
                "candidate_id": peer_candidate_id,
                "candidate_type": "heading",
                "source": "marker",
                "artifact_digest": peer.digest,
                "source_byte_start": 0,
                "source_byte_end": len("# Peer heading".encode()),
                "structural_unit_id": shared_unit_id,
            },
        ],
    },)

    rendered, _audit_result, events = render_document_skeleton(
        peer.text,
        audit,
        skeleton,
        decision_trace=trace,
    )

    assert rendered.startswith("# Peer heading")
    assert events == []


def test_docling_body_order_proves_front_matter_before_title():
    artifact = SourceArtifact.from_text(
        "docling",
        "## REVIEW\n\n## Proven title\n\n# Results\n\nBody.\n",
    )
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {
                "children": [
                    {"$ref": "#/texts/0"},
                    {"$ref": "#/texts/1"},
                    {"$ref": "#/texts/2"},
                ]
            },
            "texts": [
                {"self_ref": "#/texts/0", "label": "section_header", "text": "REVIEW"},
                {"self_ref": "#/texts/1", "label": "title", "text": "Proven title"},
                {"self_ref": "#/texts/2", "label": "section_header", "text": "Results"},
            ],
        },
    )

    hints = native_heading_hints(native)
    skeleton = build_document_skeleton(artifact, native)
    rendered, _audit_result, _events = render_document_skeleton(
        artifact.text, _audit(artifact), skeleton
    )

    assert [hint.role for hint in hints] == ["section", "title", "section"]
    assert [heading.role for heading in skeleton.headings] == [
        "metadata",
        "title",
        "section",
    ]
    assert rendered.startswith("REVIEW\n\n# Proven title\n\n## Results")


def test_native_body_occurrences_keep_exact_order_pages_regions_and_slots():
    artifact = SourceArtifact.from_text(
        "docling",
        (
            "# Proven title\n\n## Results\n\nRepeated payload.\n\n"
            "## Results\n\nRepeated payload.\n\n"
            "## References\n\nReference payload.\n"
        ),
    )
    labels = [
        ("title", "Proven title", 1),
        ("section_header", "Results", 2),
        ("text", "Repeated payload.", 2),
        ("section_header", "Results", 3),
        ("text", "Repeated payload.", 3),
        ("section_header", "References", 4),
        ("text", "Reference payload.", 4),
    ]
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {
                "children": [
                    {"$ref": f"#/texts/{index}"}
                    for index in range(len(labels))
                ]
            },
            "texts": [
                {
                    "self_ref": f"#/texts/{index}",
                    "label": label,
                    "text": text,
                    "prov": [{"page_no": page}],
                }
                for index, (label, text, page) in enumerate(labels)
            ],
        },
    )

    skeleton = build_document_skeleton(artifact, native)
    repeated = [
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.native_id in {"#/texts/2", "#/texts/4"}
    ]
    references = [
        occurrence
        for occurrence in skeleton.occurrences
        if occurrence.native_id in {"#/texts/5", "#/texts/6"}
    ]

    assert len(skeleton.occurrences) == 7
    assert skeleton.native_mapped_occurrence_count == 7
    assert [item.page_no for item in repeated] == [2, 3]
    assert repeated[0].occurrence_id != repeated[1].occurrence_id
    assert repeated[0].source_byte_start < repeated[1].source_byte_start
    assert repeated[0].slot_key != repeated[1].slot_key
    assert all(item.region == "back" for item in references)
    assert references[0].section_slot == references[1].section_slot


def test_chooser_prefers_complete_zero_error_native_title_candidate(monkeypatch):
    title = SourceArtifact.from_text(
        "grobid", "# A scientific article title\n\n## Results\n\nBody.\n"
    )
    late = SourceArtifact.from_text(
        "marker", "## Front matter\n\n# A body subsection\n\nBody.\n"
    )
    title_native = _native(
        "grobid",
        title,
        b"""<TEI><teiHeader><titleStmt><title> A scientific article title </title>
        </titleStmt></teiHeader><text><body><div><head>Results</head></div></body></text></TEI>""",
    )
    skeletons = {
        "grobid": build_document_skeleton(title, title_native),
        "marker": build_document_skeleton(late, None),
    }
    monkeypatch.setattr(
        "app.services.document_skeleton.abc_markdown_report",
        lambda text: {
            "error_rule_ids": [] if text.startswith("# A scientific") else ["S02"],
            "warning_rule_ids": [],
        },
    )

    selection = choose_document_skeleton(
        skeletons,
        {"grobid": title, "marker": late},
        preferred_source="marker",
    )

    assert selection.skeleton.source == "grobid"
    assert [entry["selected"] for entry in selection.trace] == [True, False]


def test_runtime_native_file_disappearing_degrades_only_that_receipt(tmp_path):
    pdf = tmp_path / "paper.pdf"
    markdown = tmp_path / "docling.md"
    pdf.write_bytes(b"exact pdf bytes")
    markdown.write_text("# Title\n\nBody.\n", encoding="utf-8")
    artifact = SourceArtifact.from_text("docling", markdown.read_text())
    native = json.dumps(
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": "#/texts/0"}]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title"}
            ],
        }
    ).encode()
    versions = {"docling": "2.113.0", "docling-core": "2.87.1"}
    options = {
        "do_ocr": True,
        "generate_parsed_pages": True,
        "native_style_cell_collection": "word_cells",
        "native_style_sidecar": True,
        "page_provenance": "digest_sentinel_v1",
    }
    page_provenance = build_source_page_provenance_bytes(
        source="docling",
        pdf_sha256=sha256_file(pdf),
        native_bytes=native,
        markdown_bytes=markdown.read_bytes(),
        expected_page_count=1,
        extractor_versions=versions,
        options=options,
        evidence_ranges=[],
        residual_reason="fixture",
    )
    persist_native_extractor_artifact(
        source="docling",
        output_filename=markdown,
        native_bytes=native,
        native_media_type="application/json",
        pdf_path=pdf,
        extractor_versions=versions,
        options=options,
        page_provenance_bytes=page_provenance,
        expected_page_count=1,
        covered_pages=[],
        native_style_bytes=unavailable_native_style_bytes("docling", "fixture"),
    )
    native_artifact_path(markdown, "docling").unlink()

    loaded, failures = load_runtime_native_structures(
        {"docling": artifact},
        {"docling": markdown},
        expected_pdf_sha256=sha256_file(pdf),
    )

    assert loaded == {}
    assert failures == {"docling": "FileNotFoundError"}


def test_native_heading_emphasis_projects_to_a_final_heading():
    marker = SourceArtifact.from_text(
        "marker",
        "# Article\n\n## Gene dpp response\n\nBody.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/Title/0",
                        "block_type": "Title",
                        "html": "<h1>Article</h1>",
                    },
                    {
                        "id": "/page/0/SectionHeader/1",
                        "block_type": "SectionHeader",
                        "html": "<h2>Gene <i>dpp</i> response</h2>",
                    },
                    {
                        "id": "/page/0/Text/2",
                        "block_type": "Text",
                        "html": "<p>Body.</p>",
                    },
                ],
            }],
        },
    )
    skeleton = build_document_skeleton(marker, native)

    rendered, _audit_result, events = project_native_emphasis(
        marker.text,
        _audit(marker),
        {"marker": skeleton},
        {"marker": marker},
    )

    assert rendered == "# Article\n\n## Gene *dpp* response\n\nBody.\n"
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["donor_unit_type"] == "heading"
    assert projected["target_unit_type"] == "heading"


def test_native_heading_emphasis_projects_to_a_final_caption():
    marker = SourceArtifact.from_text(
        "marker",
        "# Article\n\n## Figure 1. Gene dpp response.\n",
    )
    final = SourceArtifact.from_text(
        "grobid",
        "# Article\n\n## Results\n\nFigure 1. Gene dpp response.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/Title/0",
                        "block_type": "Title",
                        "html": "<h1>Article</h1>",
                    },
                    {
                        "id": "/page/0/SectionHeader/1",
                        "block_type": "SectionHeader",
                        "html": "<h2>Figure 1. Gene <i>dpp</i> response.</h2>",
                    },
                ],
            }],
        },
    )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(final, None),
        },
        {"marker": marker, "grobid": final},
    )

    assert rendered == (
        "# Article\n\n## Results\n\nFigure 1. Gene *dpp* response.\n"
    )
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["donor_unit_type"] == "heading"
    assert projected["target_unit_type"] == "figure_caption"


def test_body_title_evidence_can_style_an_existing_front_h1():
    marker = SourceArtifact.from_text(
        "marker", "Study of species alpha in tissue.\n"
    )
    final = SourceArtifact.from_text(
        "grobid",
        "# Study of species alpha in tissue\n\nAuthors and affiliations.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Study of species <i>alpha</i> in tissue.</p>",
                }],
            }],
        },
    )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
    )

    assert rendered == (
        "# Study of species *alpha* in tissue\n\nAuthors and affiliations.\n"
    )
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["target_unit_type"] == "heading"


def test_repeated_top_margin_native_italics_are_page_furniture_not_body_style():
    marker = SourceArtifact.from_text(
        "marker",
        "Journal Name Page 2\n\nBody one.\n\nJournal Name Page 3\n\nBody two.\n",
    )
    final = SourceArtifact.from_text("grobid", "Body one.\n\nBody two.\n")
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [
                {
                    "id": f"/page/{page}/Page/0",
                    "block_type": "Page",
                    "bbox": [0.0, 0.0, 600.0, 800.0],
                    "children": [
                        {
                            "id": f"/page/{page}/Text/0",
                            "block_type": "Text",
                            "bbox": [50.0, 25.0, 550.0, 40.0],
                            "html": (
                                f"<p>Journal <i>Name</i> Page {page + 2}</p>"
                            ),
                        },
                        {
                            "id": f"/page/{page}/Text/1",
                            "block_type": "Text",
                            "bbox": [50.0, 100.0, 550.0, 130.0],
                            "html": f"<p>Body {'one' if page == 0 else 'two'}.</p>",
                        },
                    ],
                }
                for page in range(2)
            ],
        },
    )
    skeleton = build_document_skeleton(marker, native)

    assert skeleton.native_body_emphasis_count == 2
    assert sum(
        occurrence.native_unit_type == "page_header"
        and occurrence.native_emphasis_count == 1
        for occurrence in skeleton.occurrences
    ) == 2

    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": skeleton},
        {"marker": marker},
    )

    assert rendered == final.text
    assert audit == _audit(final)
    furniture = [
        event
        for event in events
        if event.get("outcome") == "declined"
        and event.get("reason") == "native_page_furniture"
    ]
    assert len(furniture) == 2
    assert all(event["protected_claim"] is True for event in furniture)


def _native_text_only_table_skeleton(artifact):
    skeleton = build_document_skeleton(artifact, None)
    occurrence = next(
        item for item in skeleton.occurrences if item.unit_type == "paragraph"
    )
    span = NativeEmphasisSpan(
        occurrence_id="a" * 64,
        visible_start=5,
        visible_end=8,
    )
    occurrence = replace(
        occurrence,
        unit_type="table",
        native_id="native-table-1",
        native_order=0,
        native_emphasis_occurrence_ids=(span.occurrence_id,),
        native_visible_text="Gene dpp works.",
        native_emphasis_spans=(span,),
    )
    return replace(
        skeleton,
        occurrences=(occurrence,),
        native_mapped_occurrence_count=1,
        native_body_emphasis_count=1,
        mapped_native_body_emphasis_count=1,
    )


def test_native_text_fallback_places_a_claim_from_an_unsupported_markdown_unit():
    marker = SourceArtifact.from_text("marker", "Gene dpp works.\n")
    final = SourceArtifact.from_text("grobid", "Gene dpp works.\n")

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": _native_text_only_table_skeleton(marker)},
        {"marker": marker},
    )

    assert rendered == "Gene *dpp* works.\n"
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["direct_native_donor"] is True
    assert projected["donor_unit_type"] == "table"


def test_native_text_fallback_abstains_when_the_claim_interval_does_not_map():
    marker = SourceArtifact.from_text("marker", "Gene dpp works.\n")
    final = SourceArtifact.from_text("grobid", "XYZ QQQ.\n")

    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": _native_text_only_table_skeleton(marker)},
        {"marker": marker},
    )

    assert rendered == final.text
    assert audit == _audit(final)
    assert any(
        event.get("reason") == "final_unit_pair_unavailable"
        for event in events
    )
    assert not any(
        event.get("reason") == "donor_visible_text_unavailable"
        for event in events
    )


def test_below_floor_mappable_unit_reaches_numbered_selection():
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nPreviously described (30).\n\nAnchor after.\n",
    )
    final = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nIncubate for 30 min.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Previously described (<i>30</i>).",
        after="Anchor after.",
    )
    calls = []

    def choose_target(*, baseline_id, choices, **_kwargs):
        calls.append(choices)
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(final, None),
        },
        {"marker": marker, "grobid": final},
        style_selection_resolver=choose_target,
    )

    assert rendered == final.text.replace("30", "*30*")
    assert len(calls) == 1
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["style_selection_below_deterministic_floor"] is True
    assert projected["model_selected_target"] is True


@pytest.mark.parametrize("operational", [False, True])
def test_numbered_selection_failure_records_unavailable_without_crashing(operational):
    marker = SourceArtifact.from_text(
        "marker",
        "Anchor before.\n\nPreviously described (30).\n\nAnchor after.\n",
    )
    final = SourceArtifact.from_text(
        "grobid",
        "Anchor before.\n\nIncubate for 30 min.\n\nAnchor after.\n",
    )
    native = _marker_native_with_italic_paragraph(
        marker,
        before="Anchor before.",
        paragraph_html="Previously described (<i>30</i>).",
        after="Anchor after.",
    )

    from app.pipeline_errors import ProviderAdmissionError
    def unavailable_selector(**_kwargs):
        if operational:
            raise ProviderAdmissionError("admission unavailable")
        raise RuntimeError("selection service unavailable")

    if operational:
        with pytest.raises(ProviderAdmissionError):
            rendered, audit, events = project_native_emphasis(
                final.text,
                _audit(final),
                {
                    "marker": build_document_skeleton(marker, native),
                    "grobid": build_document_skeleton(final, None),
                },
                {"marker": marker, "grobid": final},
                style_selection_resolver=unavailable_selector,
            )
        return
    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {
            "marker": build_document_skeleton(marker, native),
            "grobid": build_document_skeleton(final, None),
        },
        {"marker": marker, "grobid": final},
        style_selection_resolver=unavailable_selector,
    )

    assert rendered == final.text
    assert audit == _audit(final)
    assert any(
        event.get("outcome") == "declined"
        and event.get("reason") == "model_selection_unavailable"
        and event.get("style_selection_method") == "sol_numbered_choice"
        and event.get("model_selected_target") is False
        for event in events
    )


def test_symbol_only_style_interval_maps_without_a_substitution_table():
    marker = SourceArtifact.from_text("marker", "Sample genotype +/− was measured.\n")
    final = SourceArtifact.from_text("grobid", "Sample genotype +/− was measured.\n")
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Sample genotype <i>+/−</i> was measured.</p>",
                }],
            }],
        },
    )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
    )

    assert rendered == "Sample genotype *+/−* was measured.\n"
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["target_visible_end"] - projected["target_visible_start"] == 3


def test_non_mappable_deterministic_pair_reaches_claim_mappable_selection():
    marker = SourceArtifact.from_text(
        "marker", "Methods reviewed gene dpp and samples carefully.\n"
    )
    final = SourceArtifact.from_text(
        "grobid",
        (
            "Methods reviewed gene xyz and samples carefully.\n\n"
            "The dpp assay was performed.\n"
        ),
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Methods reviewed gene <i>dpp</i> and samples carefully.</p>",
                }],
            }],
        },
    )
    calls = []

    def choose_target(*, baseline_id, choices, **_kwargs):
        calls.append(choices)
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=choose_target,
    )

    assert rendered.endswith("The *dpp* assay was performed.\n")
    assert len(calls) == 1
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["style_selection_below_deterministic_floor"] is True
    assert projected["model_selected_target"] is True


def test_one_donor_can_project_protected_claims_to_two_final_units():
    marker = SourceArtifact.from_text(
        "marker", "First alpha result and second beta result.\n"
    )
    final = SourceArtifact.from_text(
        "grobid", "First alpha result.\n\nSecond beta result.\n"
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": (
                        "<p>First <i>alpha</i> result and second "
                        "<i>beta</i> result.</p>"
                    ),
                }],
            }],
        },
    )
    calls = []

    def choose_target(*, baseline_id, choices, **_kwargs):
        calls.append(choices)
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=choose_target,
    )

    assert rendered == "First *alpha* result.\n\nSecond *beta* result.\n"
    assert {
        event["positive_style_claim_id"]
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    } == {
        event["positive_style_claim_id"]
        for event in events
        if event.get("outcome") == "eligible"
    }
    assert len(calls) == 1


def test_split_donor_preserves_executable_claim_group_and_reroutes_remainder():
    marker = SourceArtifact.from_text(
        "marker", "First alpha and gamma result and second beta result.\n"
    )
    final = SourceArtifact.from_text(
        "grobid", "First alpha and gamma result.\n\nSecond beta result.\n"
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": (
                        "<p>First <i>alpha</i> and <i>gamma</i> result and "
                        "second <i>beta</i> result.</p>"
                    ),
                }],
            }],
        },
    )
    calls = []

    def choose_target(*, baseline_id, choices, **_kwargs):
        calls.append(choices)
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=choose_target,
    )

    assert rendered == (
        "First *alpha* and *gamma* result.\n\nSecond *beta* result.\n"
    )
    assert len(calls) == 1
    selected_claim_ids = {
        event["positive_style_claim_id"]
        for event in events
        if event.get("outcome") == "projected"
        and event.get("boundary") == "open"
        and event.get("model_selected_target") is True
    }
    deterministic_claim_ids = {
        event["positive_style_claim_id"]
        for event in events
        if event.get("outcome") == "projected"
        and event.get("boundary") == "open"
        and event.get("model_selected_target") is not True
    }
    assert len(selected_claim_ids) == 1
    assert len(deterministic_claim_ids) == 2


def test_unrelated_below_floor_unit_never_reaches_numbered_selection():
    marker = SourceArtifact.from_text("marker", "Before ZZZ after.\n")
    final = SourceArtifact.from_text("grobid", "Before AAA after.\n")
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Before <i>ZZZ</i> after.</p>",
                }],
            }],
        },
    )
    calls = []

    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=lambda **kwargs: calls.append(kwargs),
    )

    assert rendered == final.text
    assert audit == _audit(final)
    assert calls == []
    assert any(
        event.get("reason") == "final_unit_pair_unavailable"
        for event in events
    )


def test_auxiliary_only_mapping_cannot_authorize_below_floor_selection():
    marker = SourceArtifact.from_text(
        "marker", "Protected ZZZ and *30*.\n"
    )
    final = SourceArtifact.from_text("grobid", "Incubate for 30 min.\n")
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Protected <i>ZZZ</i> and 30.</p>",
                }],
            }],
        },
    )
    calls = []

    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=lambda **kwargs: calls.append(kwargs),
    )

    assert rendered == final.text
    assert audit == _audit(final)
    assert calls == []
    assert any(
        event.get("protected_claim") is True
        and event.get("reason") == "final_unit_pair_unavailable"
        for event in events
    )


def test_auxiliary_mapping_cannot_keep_a_mixed_protected_pair_alive():
    marker = SourceArtifact.from_text(
        "marker", "Protected ZZZ and *30* after.\n"
    )
    final = SourceArtifact.from_text(
        "grobid", "Protected AAA and 30 after.\n"
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Protected <i>ZZZ</i> and 30 after.</p>",
                }],
            }],
        },
    )

    rendered, audit, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
    )

    assert rendered == final.text
    assert audit == _audit(final)
    assert not any(event.get("outcome") == "projected" for event in events)
    assert any(
        event.get("protected_claim") is True
        and event.get("reason") == "final_unit_pair_unavailable"
        for event in events
    )


def test_numbered_style_selection_accepts_more_than_seven_target_candidates():
    marker = SourceArtifact.from_text("marker", "Gene dpp.\n")
    final = SourceArtifact.from_text(
        "grobid", "\n\n".join(["Gene dpp."] * 9) + "\n"
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [{
                    "id": "/page/0/Text/0",
                    "block_type": "Text",
                    "html": "<p>Gene <i>dpp</i>.</p>",
                }],
            }],
        },
    )
    calls = []

    def choose_first_target(*, baseline_id, choices, **_kwargs):
        calls.append(choices)
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=choose_first_target,
    )

    assert rendered == final.text.replace("dpp", "*dpp*", 1)
    assert len(calls) == 1
    assert len(calls[0]) == 10
    projected = next(
        event
        for event in events
        if event.get("outcome") == "projected" and event.get("boundary") == "open"
    )
    assert projected["style_selection_candidate_count"] == 9


def test_model_selected_order_crossing_is_diagnostic_not_a_veto():
    marker = SourceArtifact.from_text(
        "marker",
        "Alpha one.\n\nGene dpp.\n",
    )
    final = SourceArtifact.from_text(
        "grobid",
        "Gene dpp.\n\nAlpha one.\n\nGene dpp.\n",
    )
    native = _native(
        "marker",
        marker,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/Text/0",
                        "block_type": "Text",
                        "html": "<p>Alpha <i>one</i>.</p>",
                    },
                    {
                        "id": "/page/0/Text/1",
                        "block_type": "Text",
                        "html": "<p>Gene <i>dpp</i>.</p>",
                    },
                ],
            }],
        },
    )

    def choose_first_target(*, baseline_id, choices, **_kwargs):
        return next(
            choice["candidate_id"]
            for choice in choices
            if choice["candidate_id"] != baseline_id
        )

    rendered, _audit_result, events = project_native_emphasis(
        final.text,
        _audit(final),
        {"marker": build_document_skeleton(marker, native)},
        {"marker": marker},
        style_selection_resolver=choose_first_target,
    )

    assert rendered == "Gene *dpp*.\n\nAlpha *one*.\n\nGene dpp.\n"
    crossing = next(
        event
        for event in events
        if event.get("outcome") == "projected"
        and event.get("boundary") == "open"
        and event.get("style_selection_order_crossing") is True
    )
    assert crossing["model_selected_target"] is True
    assert crossing["style_selection_donor_ordinal"] == 1
    assert crossing["style_selection_target_ordinal"] == 0
    assert not any(
        event.get("reason") == "model_selection_non_monotone"
        for event in events
    )


def test_shared_character_alignment_identity_fast_path_matches_sequence_matcher():
    import hashlib
    import json
    from difflib import SequenceMatcher
    from app.services.document_skeleton import (
        _SharedCharacterAlignment,
        _alignment_characters,
        _shared_character_alignment,
    )

    cases = [
        ("Gene dpp is active.", "Gene dpp is active.", 5, 8),
        ("A ﬁnding in dpp.", "A finding in dpp.", 2, 9),
        ("D. melanogaster (wt)", "D.  melanogaster [wt]", 0, 15),
        ("Gene dpp vs wg.", "Gene dpp and wg.", 5, 8),
    ]
    for source, target, start, end in cases:
        alignment = _shared_character_alignment(source, target)
        assert alignment is not None
        source_chars, source_positions = _alignment_characters(source)
        target_chars, target_positions = _alignment_characters(target)
        expected_opcodes = SequenceMatcher(
            None, source_chars, target_chars, autojunk=False
        ).get_opcodes()
        expected_map: list[int | None] = [None] * len(source_chars)
        for tag, left_start, left_end, right_start, _right_end in expected_opcodes:
            if tag != "equal":
                continue
            for offset in range(left_end - left_start):
                expected_map[left_start + offset] = right_start + offset
        expected_digest = hashlib.sha256(
            json.dumps(expected_opcodes, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        reference = _SharedCharacterAlignment(
            source=source,
            target=target,
            source_positions=source_positions,
            target_positions=target_positions,
            source_to_target=tuple(expected_map),
            alignment_digest=expected_digest,
        )
        assert alignment.source_positions == source_positions
        assert alignment.target_positions == target_positions
        assert alignment.source_to_target == tuple(expected_map)
        assert alignment.alignment_digest == expected_digest
        first_interval = alignment.interval(start, end)
        second_interval = alignment.interval(start, end)
        assert first_interval is not None
        assert first_interval == reference.interval(start, end)
        assert second_interval == first_interval

    assert _shared_character_alignment("", "abc") is None
    assert _shared_character_alignment("---", "---") is None
    assert _shared_character_alignment("abc", "...") is None


def test_adjacent_italic_spans_separate_across_punctuation_and_merge_spaces_or_period_space():
    text = (
        "# Title\n\n## Results\n\n"
        "Genes dpp, wg; en / hh in D. melanogaster and Drosophila simulans. "
        "We tested dpp. wg was also active.\n"
    )
    artifact = SourceArtifact.from_text("docling", text)
    line = (
        "Genes dpp, wg; en / hh in D. melanogaster and Drosophila simulans. "
        "We tested dpp. wg was also active."
    )
    second_dpp = line.index("dpp", line.index("We tested"))
    second_wg = line.index("wg", second_dpp)
    style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [{
                "native_id": "docling-line-1",
                "text": line,
                "italic_spans": [
                    {"start": line.index("dpp"), "end": line.index("dpp") + 3, "styles": ["Times-Italic"]},
                    {"start": line.index("wg"), "end": line.index("wg") + 2, "styles": ["Times-Italic"]},
                    {"start": line.index(" en ") + 1, "end": line.index(" en ") + 3, "styles": ["Times-Italic"]},
                    {"start": line.index("hh"), "end": line.index("hh") + 2, "styles": ["Times-Italic"]},
                    {"start": line.index("D."), "end": line.index("D.") + 1, "styles": ["Times-Italic"]},
                    {"start": line.index("melanogaster"), "end": line.index("melanogaster") + 12, "styles": ["Times-Italic"]},
                    {"start": line.index("Drosophila"), "end": line.index("Drosophila") + 10, "styles": ["Times-Italic"]},
                    {"start": line.index("simulans"), "end": line.index("simulans") + 8, "styles": ["Times-Italic"]},
                    {"start": second_dpp, "end": second_dpp + 3, "styles": ["Times-Italic"]},
                    {"start": second_wg, "end": second_wg + 2, "styles": ["Times-Italic"]},
                ],
            }],
        }],
    }
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/texts/2"}]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": line, "prov": [{"page_no": 1}]},
            ],
        },
        style,
    )
    rendered, _audit_result, _events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": build_document_skeleton(artifact, native)},
        {"docling": artifact},
    )
    assert (
        "Genes *dpp*, *wg*; *en* / *hh* in *D. melanogaster* and *Drosophila simulans*. "
        "We tested *dpp*. *wg* was also active."
        in rendered
    )


def test_native_style_mapping_handles_multipage_hyphenation_headings_and_page_cursor():
    text = (
        "# Title\n\n"
        "## Expression of dpp in wings\n\n"
        "First page begins with Drosophila melanogaster wing discs. "
        "Second page continues with wg signaling in embryos.\n"
    )
    artifact = SourceArtifact.from_text("docling", text)
    style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [
            {
                "page_no": 1,
                "lines": [
                    {
                        "native_id": "p1-plain-noise",
                        "text": "Second page continues with wg signaling",
                        "italic_spans": [],
                    },
                    {
                        "native_id": "p1-heading",
                        "text": "Expression of dpp in wings",
                        "italic_spans": [{"start": 14, "end": 17, "styles": ["AdvOT.I"]}],
                    },
                    {
                        "native_id": "p1-hyphen",
                        "text": "First page begins with Drosophila melano-",
                        "italic_spans": [{"start": 23, "end": 33, "styles": ["AdvOT.I"]}],
                    },
                ],
            },
            {
                "page_no": 2,
                "lines": [
                    {
                        "native_id": "p2-cont",
                        "text": "Second page continues with wg signaling in embryos.",
                        "italic_spans": [{"start": 27, "end": 29, "styles": ["AdvOT.I"]}],
                    },
                ],
            },
        ],
    }
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/texts/2"}]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Expression of dpp in wings", "prov": [{"page_no": 1}]},
                {
                    "self_ref": "#/texts/2",
                    "label": "text",
                    "text": (
                        "First page begins with Drosophila melanogaster wing discs. "
                        "Second page continues with wg signaling in embryos."
                    ),
                    "prov": [{"page_no": 1}, {"page_no": 2}],
                },
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)
    assert len(skeleton.native_style_occurrences) == 3
    rendered, _audit_result, _events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )
    assert "## Expression of *dpp* in wings" in rendered
    assert "*Drosophila* melanogaster" in rendered
    assert "with *wg* signaling" in rendered


def test_shared_character_alignment_interval_preserves_short_genes_and_rejects_scattered_noise():
    from app.services.document_skeleton import _shared_character_alignment

    # Preserve 1-2 char Drosophila gene symbols in matching prose.
    short_align = _shared_character_alignment(
        "Mutant w and wg alleles.", "Mutant w and wg alleles."
    )
    assert short_align is not None
    w_iv = short_align.interval(7, 8)
    wg_iv = short_align.interval(13, 15)
    assert w_iv is not None and short_align.target[w_iv.target_visible_start:w_iv.target_visible_end] == "w"
    assert wg_iv is not None and short_align.target[wg_iv.target_visible_start:wg_iv.target_visible_end] == "wg"

    # Reject scattered character matches on unrelated text (running header vs date line).
    noise_align = _shared_character_alignment(
        "Genes 2026", "Accepted: 12 November 2026"
    )
    assert noise_align is not None
    assert noise_align.interval(0, 5) is None

    # Reject 1-3 char complete tokens expanding into a different word or
    # matching scattered non-contiguous characters (e.g. arm -> ATM), and
    # reject >50% expansion on longer spans (e.g. cad -> cadherin).
    for src, tgt, s0, s1 in (
        ("the w gene", "the with gene", 4, 5),
        ("the w gene", "the wg gene", 4, 5),
        ("the en gene", "the end gene", 4, 6),
        ("the arm gene", "the ATM gene", 4, 7),
        ("the cad gene", "the cadherin gene", 4, 7),
    ):
        align = _shared_character_alignment(src, tgt)
        assert align is not None
        assert align.interval(s0, s1) is None

    # Preserve longer OCR-fragment alignment when >= 2/3 contiguous chars match.
    ocr_align = _shared_character_alignment(
        "Strain Pseudomonas fuores was tested.",
        "Strain Pseudomonas fluorescens was tested.",
    )
    assert ocr_align is not None
    ocr_iv = ocr_align.interval(7, 25)
    assert ocr_iv is not None
    assert (
        ocr_align.target[ocr_iv.target_visible_start : ocr_iv.target_visible_end]
        == "Pseudomonas fluorescens"
    )


def test_unique_normalized_containment_pairs_split_paragraph_deterministically():
    donor_md = (
        "# Title\n\n## Results\n\n"
        "The expression of dpp in Drosophila embryos was quantified.\n"
    )
    final_md = (
        "# Title\n\n## Results\n\n"
        "In this experiment we analyzed larval development across three stages. "
        "The expression of dpp in Drosophila embryos was quantified. "
        "Additional controls confirmed reproducible wing patterning outcomes across all replicates.\n"
    )
    donor_art = SourceArtifact.from_text("marker", donor_md)
    final_art = SourceArtifact.from_text("grobid", final_md)
    native = _native(
        "marker",
        donor_art,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {"id": "/page/0/Title/0", "block_type": "Title", "html": "<h1>Title</h1>"},
                    {"id": "/page/0/SectionHeader/1", "block_type": "SectionHeader", "html": "<h2>Results</h2>"},
                    {
                        "id": "/page/0/Text/2",
                        "block_type": "Text",
                        "html": "<p>The expression of <i>dpp</i> in <i>Drosophila</i> embryos was quantified.</p>",
                    },
                ],
            }],
        },
    )
    rendered, _audit_result, events = project_native_emphasis(
        final_md,
        _audit(final_art),
        {"marker": build_document_skeleton(donor_art, native)},
        {"marker": donor_art},
        style_selection_resolver=None,
    )
    assert "The expression of *dpp* in *Drosophila* embryos was quantified." in rendered
    assert not any(event.get("unit_pair_ambiguous") is True for event in events)


def test_front_matter_projects_title_and_unheaded_abstract_but_skips_authors_and_affiliations():
    abstract_plain = (
        "We show that dpp regulates wing growth in Drosophila melanogaster across larval "
        "development and that this signaling pathway is conserved across insects."
    )
    text = (
        "# Regulation of dpp in Drosophila melanogaster\n\n"
        "Alice Smith<sup>1</sup>, Bob Jones<sup>2</sup>\n\n"
        "1 Department of Genetics, Example University, Cambridge, MA.\n\n"
        f"{abstract_plain}\n\n"
        "## Results\n\n"
        "Gene wg was expressed in discs.\n"
    )
    marker_art = SourceArtifact.from_text("marker", text)
    native = _native(
        "marker",
        marker_art,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {
                        "id": "/page/0/Title/0",
                        "block_type": "Title",
                        "html": "<h1>Regulation of <i>dpp</i> in <i>Drosophila melanogaster</i></h1>",
                    },
                    {
                        "id": "/page/0/Text/1",
                        "block_type": "Text",
                        "html": "<p><i>Alice Smith</i><sup>1</sup>, Bob Jones<sup>2</sup></p>",
                    },
                    {
                        "id": "/page/0/Text/2",
                        "block_type": "Text",
                        "html": "<p>1 <i>Department of Genetics</i>, Example University, Cambridge, MA.</p>",
                    },
                    {
                        "id": "/page/0/Text/3",
                        "block_type": "Text",
                        "html": (
                            "<p>We show that <i>dpp</i> regulates wing growth in "
                            "<i>Drosophila melanogaster</i> across larval development and "
                            "that this signaling pathway is conserved across insects.</p>"
                        ),
                    },
                    {
                        "id": "/page/0/SectionHeader/4",
                        "block_type": "SectionHeader",
                        "html": "<h2>Results</h2>",
                    },
                    {
                        "id": "/page/0/Text/5",
                        "block_type": "Text",
                        "html": "<p>Gene <i>wg</i> was expressed in discs.</p>",
                    },
                ],
            }],
        },
    )
    skeleton = build_document_skeleton(marker_art, native)
    rendered, _audit_result, _events = project_native_emphasis(
        text,
        _audit(marker_art),
        {"marker": skeleton},
        {"marker": marker_art},
    )
    assert "# Regulation of *dpp* in *Drosophila melanogaster*" in rendered
    assert "We show that *dpp* regulates wing growth in *Drosophila melanogaster*" in rendered
    assert "Gene *wg* was expressed in discs." in rendered
    assert "*Alice Smith*" not in rendered
    assert "*Department of Genetics*" not in rendered


def test_front_matter_excludes_unnumbered_affiliations_and_bylines_but_keeps_superscript_abstract():
    from app.services.document_skeleton import _is_front_abstract_paragraph

    assert not _is_front_abstract_paragraph(
        "Howard Hughes Medical Institute and Department of Molecular Biology, Massachusetts General Hospital, Boston, Massachusetts.",
        "Howard Hughes Medical Institute and Department of Molecular Biology, Massachusetts General Hospital, Boston, Massachusetts.",
    )
    assert not _is_front_abstract_paragraph(
        "Division of genetics and development, University of Cambridge, United Kingdom.",
        "Division of genetics and development, University of Cambridge, United Kingdom.",
    )
    assert not _is_front_abstract_paragraph(
        "Alice Smith, Bob Jones, Carol Lee, David Kim, Eve Chen, and Rachel Anderson.",
        "Alice Smith, Bob Jones, Carol Lee, David Kim, Eve Chen, and Rachel Anderson.",
    )
    assert _is_front_abstract_paragraph(
        "Published studies on dpp mutants in w<sup>1118</sup> larvae revealed conserved wing signaling.",
        "Published studies on dpp mutants in w1118 larvae revealed conserved wing signaling.",
    )
    assert _is_front_abstract_paragraph(
        "Gene dpp controls dorsal wing patterning in embryos.",
        "Gene dpp controls dorsal wing patterning in embryos.",
    )

    # Explicit native GROBID <abstract> preserves italics even when concise (<40 chars).
    short_abs = "We show that dpp controls wing growth."
    grobid_md = f"# Title\n\n{short_abs}\n\n## Results\n\nBody prose.\n"
    grobid_art = SourceArtifact.from_text("grobid", grobid_md)
    tei = (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<teiHeader><fileDesc><titleStmt><title>Title</title></titleStmt></fileDesc>"
        f'<profileDesc><abstract><p>{short_abs.replace("dpp", """<hi rend="italic">dpp</hi>""")}</p></abstract></profileDesc>'
        "</teiHeader><text><body><div><head>Results</head><p>Body prose.</p></div></body></text></TEI>"
    ).encode()
    native = _native("grobid", grobid_art, tei)
    rendered, _audit_res, _events = project_native_emphasis(
        grobid_md,
        _audit(grobid_art),
        {"grobid": build_document_skeleton(grobid_art, native)},
        {"grobid": grobid_art},
    )
    assert "We show that *dpp* controls wing growth." in rendered


def test_hyphen_trimming_abstains_on_ambiguous_hits_and_trimmed_italic_edges():
    text = (
        "# Title\n\n## Results\n\n"
        "These cells express dpp melanogaster markers. These cells express dpp during development.\n\n"
        "These cells express dpp under different conditions.\n\n"
        "The wingless pathway regulates wing morphogenesis in discs.\n"
    )
    artifact = SourceArtifact.from_text("docling", text)
    ambig_line = "These cells express dpp melano-"
    edge_line = "The pathway regulates disc wing-"
    style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [
                {
                    "native_id": "ambig-hyphen",
                    "text": ambig_line,
                    "italic_spans": [{"start": ambig_line.index("dpp"), "end": ambig_line.index("dpp") + 3, "styles": ["AdvOT.I"]}],
                },
                {
                    "native_id": "edge-italic-hyphen",
                    "text": edge_line,
                    "italic_spans": [{"start": edge_line.index("wing"), "end": edge_line.index("wing") + 4, "styles": ["AdvOT.I"]}],
                },
            ],
        }],
    }
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(5)]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "These cells express dpp melanogaster markers. These cells express dpp during development.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/3", "label": "text", "text": "These cells express dpp under different conditions.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/4", "label": "text", "text": "The wingless pathway regulates wing morphogenesis in discs.", "prov": [{"page_no": 1}]},
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)
    assert skeleton.native_style_occurrences == ()
    # Projection must NOT retry rejected ambiguous or hyphen-edge style lines as
    # standalone auxiliary donors and accidentally style the wrong word.
    rendered, _audit_res, _events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )
    assert "*wing*" not in rendered
    assert "*dpp*" not in rendered

    # Two-span hyphenated line: keep the uniquely matched interior span (*en*)
    # while dropping only the trimmed hyphen-edge fragment (wing-).
    two_span_text = (
        "# Title\n\n## Results\n\n"
        "The en gene regulates wingless expression before wing growth.\n"
    )
    two_span_art = SourceArtifact.from_text("docling", two_span_text)
    two_span_line = "The en gene regulates wing-"
    two_span_style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [{
                "native_id": "two-span-hyphen",
                "text": two_span_line,
                "italic_spans": [
                    {"start": two_span_line.index(" en ") + 1, "end": two_span_line.index(" en ") + 3, "styles": ["AdvOT.I"]},
                    {"start": two_span_line.index("wing"), "end": two_span_line.index("wing") + 4, "styles": ["AdvOT.I"]},
                ],
            }],
        }],
    }
    two_span_native = _native(
        "docling",
        two_span_art,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(3)]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "The en gene regulates wingless expression before wing growth.", "prov": [{"page_no": 1}]},
            ],
        },
        two_span_style,
    )
    two_span_skeleton = build_document_skeleton(two_span_art, two_span_native)
    assert two_span_skeleton.native_style_emphasis_count == 2
    assert two_span_skeleton.mapped_native_style_emphasis_count == 1
    assert two_span_skeleton.unmapped_native_style_emphasis_count == 1
    two_span_rendered, _a, _e = project_native_emphasis(
        two_span_text,
        _audit(two_span_art),
        {"docling": two_span_skeleton},
        {"docling": two_span_art},
    )
    assert "The *en* gene regulates wingless expression before wing growth." in two_span_rendered
    assert "*wing*" not in two_span_rendered

    # Even when the trimmed interior fails to match (e.g. regulates vs regulated),
    # auxiliary fallback projection must still filter out the trimmed hyphen-edge span.
    mismatch_text = (
        "# Title\n\n## Results\n\n"
        "The en gene regulated cells before testing wing growth.\n"
    )
    mismatch_art = SourceArtifact.from_text("docling", mismatch_text)
    mismatch_native = _native(
        "docling",
        mismatch_art,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(3)]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "The en gene regulated cells before testing wing growth.", "prov": [{"page_no": 1}]},
            ],
        },
        two_span_style,
    )
    mismatch_skeleton = build_document_skeleton(mismatch_art, mismatch_native)
    mismatch_rendered, _ma, _me = project_native_emphasis(
        mismatch_text,
        _audit(mismatch_art),
        {"docling": mismatch_skeleton},
        {"docling": mismatch_art},
    )
    assert "The *en* gene regulated cells before testing wing growth." in mismatch_rendered
    assert "*wing*" not in mismatch_rendered


def test_native_style_mapping_recovers_split_ligatures_html_entities_and_two_column_order():
    text = (
        "# Title\n\n## Results\n\n"
        "First column examines early-onset MB-speci fi c Atg5 knockdown in wild-type fl ies.\n\n"
        "Second column tests ellipsoid body ( R58H05 -Gal4&gt;UASAtg5 -RNAi; Fig. 1).\n"
    )
    artifact = SourceArtifact.from_text("docling", text)
    # Emit second-column line BEFORE first-column line on the same page to simulate
    # two-column PDF line ordering after page cursor advancement.
    line_col2 = "Second column tests ellipsoid body (R58H05-Gal4>UAS-Atg5-RNAi; Fig. 1)."
    line_col1 = "First column examines early-onset MB-specific Atg5 knockdown in wild-type flies."
    style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [
                {
                    "native_id": "col2-line",
                    "text": line_col2,
                    "italic_spans": [
                        {"start": line_col2.index("R58H05"), "end": line_col2.index("R58H05") + 6, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "col1-line",
                    "text": line_col1,
                    "italic_spans": [
                        {"start": line_col1.index("Atg5"), "end": line_col1.index("Atg5") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
            ],
        }],
    }
    native = _native(
        "docling",
        artifact,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(4)]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "First column examines early-onset MB-speci fi c Atg5 knockdown in wild-type fl ies.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/3", "label": "text", "text": "Second column tests ellipsoid body ( R58H05 -Gal4&gt;UASAtg5 -RNAi; Fig. 1).", "prov": [{"page_no": 1}]},
            ],
        },
        style,
    )
    skeleton = build_document_skeleton(artifact, native)
    assert skeleton.mapped_native_style_emphasis_count == 2
    rendered, _audit_res, _events = project_native_emphasis(
        text,
        _audit(artifact),
        {"docling": skeleton},
        {"docling": artifact},
    )
    assert "MB-speci fi c *Atg5* knockdown" in rendered
    assert "*R58H05* -Gal4&gt;" in rendered

    # Identity fallback preserves comparison operators (> vs <), text between
    # paired < ... > operators, and rejects overlapping repeated occurrences
    # through final projection.
    guard_text = (
        "# Title\n\n## Results\n\n"
        "We measured Atg5 expression at concentrations < 5 units.\n\n"
        "Assay results showed x < 7 and y > 3 in dpp mutants.\n\n"
        "Threshold tests had hh levels > 15 units and P < 1e5 in controls.\n\n"
        "Gene wg was expressed. Gene wg was expressed. Gene wg was expressed.\n\n"
        "Decimal readout showed x > 1.5 units and P < 1e-5 in en larvae.\n\n"
        "Atg7 levels < 15 units.\n\n"
        "A shift of \u22125 mV altered eya expression.\n\n"
        "BarH1 was measured in group 1. 5 samples were tested.\n\n"
        "Brm was expressed at levels > 5 units.\n\n"
        "We measured CycE < 25 nM in controls.\n\n"
        "E2f1 expression changed when x > .5 units.\n\n"
        "A shift of \u2212.5 mV altered Gcm expression.\n\n"
        "A shift of 1.5 mV altered Hh2 expression.\n\n"
        "Untreated cells showed Mad induction.\n\n"
        "We measured MyCycE > 15 nM in controls.\n\n"
        "A dose of 1.5e-3 M induced Nkd expression.\n\n"
        "A dose of 1e\u22125 M induced Otd expression.\n\n"
        "Untreated Pan cells.\n\n"
        "MyPax > 15 nM.\n\n"
        "Ptc expression in CD4\u2212 cells.\n\n"
        "We observed loss of Rbf in \u2212/\u2212 controls.\n\n"
        "CD3\u2212\n\n"
        "Smo expression in CD4+CD8+ cells.\n\n"
        "Tin was measured at 5 mV.\n\n"
        "Tsh expression in CD8 cells.\n\n"
        "Ubx expression in CD19+ cells.\n\n"
        "Wnt2 expression in GFP+CD8+ cells.\n\n"
        "We measured expression of CD20+.\n\n"
        "Zfh1 expression in GFP-CD8+ cells.\n\n"
        "AbdA expression in GFPCD8+ cells.\n\n"
        "AbdB expression in GFPCD8+ cells.\n\n"
        "Antp expression in GFP-CD8+ cells.\n\n"
        "Awh expression in GFPCD8- cells.\n\n"
        "Bcd expression in GFP-CD8- cells.\n\n"
        "We measured expression of GFP-CD8+ cells.\n\n"
        "A shift of \u22125 mV altered fkh expression in flies.\n\n"
        "A shift of 5 mV altered fkh expression in fl ies.\n"
    )
    guard_art = SourceArtifact.from_text("docling", guard_text)
    line_gt = "We measured Atg5 expression at concentrations > 5 units."
    line_paired = "Assay results showed x < 2 and y > 3 in dpp mutants."
    line_exp = "Threshold tests had hh levels > 15 units and P < 1e-5 in controls."
    line_prefix_num = "Threshold tests had hh levels > 1"
    line_overlap = "Gene wg was expressed; Gene wg was expressed."
    line_dec_prefix = "Decimal readout showed x > 1"
    line_sci_prefix = "Decimal readout showed x > 1.5 units and P < 1"
    line_short_op = "Atg7 levels > 15 units."
    line_signed_num = "5 mV altered eya expression."
    line_sentence_period = "BarH1 was measured in group 1."
    line_leading_dot = "Brm was expressed at levels > .5 units."
    line_tiny_op = "CycE > 15 nM."
    line_signed_dot = "E2f1 expression changed when x > \u2212.5 units."
    line_lead_dot_neg = ".5 mV altered Gcm expression."
    line_lead_dot_int = ".5 mV altered Hh2 expression."
    line_mid_word = "Treated cells showed Mad induction."
    line_mid_gene = "CycE > 15 nM in controls."
    line_lead_dot_sci = ".5e-3 M induced Nkd expression."
    line_exp_suffix = "\u22125 M induced Otd expression."
    line_short_mid_word = "Treated Pan cells."
    line_short_mid_gene = "Pax > 15 nM."
    line_marker_sign = "Ptc expression in CD4+ cells."
    line_genotype_sign = "We observed loss of Rbf in +/+ controls."
    line_short_marker = "CD3+"
    line_adj_marker = "Smo expression in CD4-CD8+ cells."
    line_missing_neg = "Tin was measured at \u22125 mV."
    line_missing_plus = "Tsh expression in CD8+ cells."
    line_extra_plus = "Ubx expression in CD19 cells."
    line_letter_marker = "Wnt2 expression in GFP-CD8+ cells."
    line_trailing_plus = "We measured expression of CD20."
    line_equiv_minus = "Zfh1 expression in GFP\u2212CD8+ cells."
    line_missing_minus = "AbdA expression in GFP\u2212CD8+ cells."
    line_missing_ascii_minus = "AbdB expression in GFP-CD8+ cells."
    line_extra_ascii_minus = "Antp expression in GFPCD8+ cells."
    line_trail_ascii_neg_1 = "Awh expression in GFP-CD8- cells."
    line_trail_ascii_neg_2 = "Bcd expression in GFPCD8- cells."
    line_trailing_hyphen = "We measured expression of GFP."
    line_deferred_valid = "5 mV altered fkh expression in flies."
    guard_style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "docling",
        "status": "available",
        "pages": [{
            "page_no": 1,
            "lines": [
                {
                    "native_id": "op-mismatch",
                    "text": line_gt,
                    "italic_spans": [
                        {"start": line_gt.index("Atg5"), "end": line_gt.index("Atg5") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "paired-op-mismatch",
                    "text": line_paired,
                    "italic_spans": [
                        {"start": line_paired.index("dpp"), "end": line_paired.index("dpp") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "exp-sign-mismatch",
                    "text": line_exp,
                    "italic_spans": [
                        {"start": line_exp.index("hh"), "end": line_exp.index("hh") + 2, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "num-boundary-mismatch",
                    "text": line_prefix_num,
                    "italic_spans": [
                        {"start": line_prefix_num.index("hh"), "end": line_prefix_num.index("hh") + 2, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "overlap-ambig",
                    "text": line_overlap,
                    "italic_spans": [
                        {"start": line_overlap.index("wg"), "end": line_overlap.index("wg") + 2, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "dec-prefix-mismatch",
                    "text": line_dec_prefix,
                    "italic_spans": [
                        {"start": line_dec_prefix.index("Decimal"), "end": line_dec_prefix.index("Decimal") + 7, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "sci-prefix-mismatch",
                    "text": line_sci_prefix,
                    "italic_spans": [
                        {"start": line_sci_prefix.index("Decimal"), "end": line_sci_prefix.index("Decimal") + 7, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "short-op-mismatch",
                    "text": line_short_op,
                    "italic_spans": [
                        {"start": line_short_op.index("Atg7"), "end": line_short_op.index("Atg7") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "signed-num-mismatch",
                    "text": line_signed_num,
                    "italic_spans": [
                        {"start": line_signed_num.index("eya"), "end": line_signed_num.index("eya") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "sentence-period-valid",
                    "text": line_sentence_period,
                    "italic_spans": [
                        {"start": line_sentence_period.index("BarH1"), "end": line_sentence_period.index("BarH1") + 5, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "leading-dot-mismatch",
                    "text": line_leading_dot,
                    "italic_spans": [
                        {"start": line_leading_dot.index("Brm"), "end": line_leading_dot.index("Brm") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "tiny-op-mismatch",
                    "text": line_tiny_op,
                    "italic_spans": [
                        {"start": line_tiny_op.index("CycE"), "end": line_tiny_op.index("CycE") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "signed-dot-mismatch",
                    "text": line_signed_dot,
                    "italic_spans": [
                        {"start": line_signed_dot.index("E2f1"), "end": line_signed_dot.index("E2f1") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "lead-dot-neg-mismatch",
                    "text": line_lead_dot_neg,
                    "italic_spans": [
                        {"start": line_lead_dot_neg.index("Gcm"), "end": line_lead_dot_neg.index("Gcm") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "lead-dot-int-mismatch",
                    "text": line_lead_dot_int,
                    "italic_spans": [
                        {"start": line_lead_dot_int.index("Hh2"), "end": line_lead_dot_int.index("Hh2") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "mid-word-mismatch",
                    "text": line_mid_word,
                    "italic_spans": [
                        {"start": line_mid_word.index("Mad"), "end": line_mid_word.index("Mad") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "mid-gene-mismatch",
                    "text": line_mid_gene,
                    "italic_spans": [
                        {"start": line_mid_gene.index("CycE"), "end": line_mid_gene.index("CycE") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "lead-dot-sci-mismatch",
                    "text": line_lead_dot_sci,
                    "italic_spans": [
                        {"start": line_lead_dot_sci.index("Nkd"), "end": line_lead_dot_sci.index("Nkd") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "exp-suffix-mismatch",
                    "text": line_exp_suffix,
                    "italic_spans": [
                        {"start": line_exp_suffix.index("Otd"), "end": line_exp_suffix.index("Otd") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "short-mid-word-mismatch",
                    "text": line_short_mid_word,
                    "italic_spans": [
                        {"start": line_short_mid_word.index("Pan"), "end": line_short_mid_word.index("Pan") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "short-mid-gene-mismatch",
                    "text": line_short_mid_gene,
                    "italic_spans": [
                        {"start": line_short_mid_gene.index("Pax"), "end": line_short_mid_gene.index("Pax") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "marker-sign-mismatch",
                    "text": line_marker_sign,
                    "italic_spans": [
                        {"start": line_marker_sign.index("Ptc"), "end": line_marker_sign.index("Ptc") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "genotype-sign-mismatch",
                    "text": line_genotype_sign,
                    "italic_spans": [
                        {"start": line_genotype_sign.index("Rbf"), "end": line_genotype_sign.index("Rbf") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "short-marker-mismatch",
                    "text": line_short_marker,
                    "italic_spans": [
                        {"start": 0, "end": 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "adj-marker-mismatch",
                    "text": line_adj_marker,
                    "italic_spans": [
                        {"start": line_adj_marker.index("Smo"), "end": line_adj_marker.index("Smo") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "missing-neg-mismatch",
                    "text": line_missing_neg,
                    "italic_spans": [
                        {"start": line_missing_neg.index("Tin"), "end": line_missing_neg.index("Tin") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "missing-plus-mismatch",
                    "text": line_missing_plus,
                    "italic_spans": [
                        {"start": line_missing_plus.index("Tsh"), "end": line_missing_plus.index("Tsh") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "extra-plus-mismatch",
                    "text": line_extra_plus,
                    "italic_spans": [
                        {"start": line_extra_plus.index("Ubx"), "end": line_extra_plus.index("Ubx") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "letter-marker-mismatch",
                    "text": line_letter_marker,
                    "italic_spans": [
                        {"start": line_letter_marker.index("Wnt2"), "end": line_letter_marker.index("Wnt2") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "trailing-plus-mismatch",
                    "text": line_trailing_plus,
                    "italic_spans": [
                        {"start": line_trailing_plus.index("CD20"), "end": line_trailing_plus.index("CD20") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "equiv-minus-valid",
                    "text": line_equiv_minus,
                    "italic_spans": [
                        {"start": line_equiv_minus.index("Zfh1"), "end": line_equiv_minus.index("Zfh1") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "missing-minus-mismatch",
                    "text": line_missing_minus,
                    "italic_spans": [
                        {"start": line_missing_minus.index("AbdA"), "end": line_missing_minus.index("AbdA") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "missing-ascii-minus-mismatch",
                    "text": line_missing_ascii_minus,
                    "italic_spans": [
                        {"start": line_missing_ascii_minus.index("AbdB"), "end": line_missing_ascii_minus.index("AbdB") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "extra-ascii-minus-mismatch",
                    "text": line_extra_ascii_minus,
                    "italic_spans": [
                        {"start": line_extra_ascii_minus.index("Antp"), "end": line_extra_ascii_minus.index("Antp") + 4, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "trail-ascii-neg-1",
                    "text": line_trail_ascii_neg_1,
                    "italic_spans": [
                        {"start": line_trail_ascii_neg_1.index("Awh"), "end": line_trail_ascii_neg_1.index("Awh") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "trail-ascii-neg-2",
                    "text": line_trail_ascii_neg_2,
                    "italic_spans": [
                        {"start": line_trail_ascii_neg_2.index("Bcd"), "end": line_trail_ascii_neg_2.index("Bcd") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "trailing-hyphen-mismatch",
                    "text": line_trailing_hyphen,
                    "italic_spans": [
                        {"start": line_trailing_hyphen.index("GFP"), "end": line_trailing_hyphen.index("GFP") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
                {
                    "native_id": "deferred-valid-ligature",
                    "text": line_deferred_valid,
                    "italic_spans": [
                        {"start": line_deferred_valid.index("fkh"), "end": line_deferred_valid.index("fkh") + 3, "styles": ["AdvOT.I"]},
                    ],
                },
            ],
        }],
    }
    guard_native = _native(
        "docling",
        guard_art,
        {
            "schema_name": "DoclingDocument",
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(39)]},
            "texts": [
                {"self_ref": "#/texts/0", "label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/1", "label": "section_header", "text": "Results", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/2", "label": "text", "text": "We measured Atg5 expression at concentrations < 5 units.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/3", "label": "text", "text": "Assay results showed x < 7 and y > 3 in dpp mutants.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/4", "label": "text", "text": "Threshold tests had hh levels > 15 units and P < 1e5 in controls.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/5", "label": "text", "text": "Gene wg was expressed. Gene wg was expressed. Gene wg was expressed.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/6", "label": "text", "text": "Decimal readout showed x > 1.5 units and P < 1e-5 in en larvae.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/7", "label": "text", "text": "Atg7 levels < 15 units.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/8", "label": "text", "text": "A shift of \u22125 mV altered eya expression.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/9", "label": "text", "text": "BarH1 was measured in group 1. 5 samples were tested.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/10", "label": "text", "text": "Brm was expressed at levels > 5 units.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/11", "label": "text", "text": "We measured CycE < 25 nM in controls.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/12", "label": "text", "text": "E2f1 expression changed when x > .5 units.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/13", "label": "text", "text": "A shift of \u2212.5 mV altered Gcm expression.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/14", "label": "text", "text": "A shift of 1.5 mV altered Hh2 expression.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/15", "label": "text", "text": "Untreated cells showed Mad induction.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/16", "label": "text", "text": "We measured MyCycE > 15 nM in controls.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/17", "label": "text", "text": "A dose of 1.5e-3 M induced Nkd expression.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/18", "label": "text", "text": "A dose of 1e\u22125 M induced Otd expression.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/19", "label": "text", "text": "Untreated Pan cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/20", "label": "text", "text": "MyPax > 15 nM.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/21", "label": "text", "text": "Ptc expression in CD4\u2212 cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/22", "label": "text", "text": "We observed loss of Rbf in \u2212/\u2212 controls.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/23", "label": "text", "text": "CD3\u2212", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/24", "label": "text", "text": "Smo expression in CD4+CD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/25", "label": "text", "text": "Tin was measured at 5 mV.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/26", "label": "text", "text": "Tsh expression in CD8 cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/27", "label": "text", "text": "Ubx expression in CD19+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/28", "label": "text", "text": "Wnt2 expression in GFP+CD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/29", "label": "text", "text": "We measured expression of CD20+.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/30", "label": "text", "text": "Zfh1 expression in GFP-CD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/31", "label": "text", "text": "AbdA expression in GFPCD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/32", "label": "text", "text": "AbdB expression in GFPCD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/33", "label": "text", "text": "Antp expression in GFP-CD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/34", "label": "text", "text": "Awh expression in GFPCD8- cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/35", "label": "text", "text": "Bcd expression in GFP-CD8- cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/36", "label": "text", "text": "We measured expression of GFP-CD8+ cells.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/37", "label": "text", "text": "A shift of \u22125 mV altered fkh expression in flies.", "prov": [{"page_no": 1}]},
                {"self_ref": "#/texts/38", "label": "text", "text": "A shift of 5 mV altered fkh expression in fl ies.", "prov": [{"page_no": 1}]},
            ],
        },
        guard_style,
    )
    guard_skeleton = build_document_skeleton(guard_art, guard_native)
    assert guard_skeleton.mapped_native_style_emphasis_count == 3
    assert {0, 1, 2, 4, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36} <= guard_skeleton.rejected_native_style_orders
    guard_rendered, _ga, _ge = project_native_emphasis(
        guard_text,
        _audit(guard_art),
        {"docling": guard_skeleton},
        {"docling": guard_art},
    )
    assert "*Atg5*" not in guard_rendered
    assert "*dpp*" not in guard_rendered
    assert "*hh*" not in guard_rendered
    assert "*wg*" not in guard_rendered
    assert "*Decimal*" not in guard_rendered
    assert "*Atg7*" not in guard_rendered
    assert "*eya*" not in guard_rendered
    assert "*BarH1* was measured in group 1. 5 samples were tested." in guard_rendered
    assert "*Brm*" not in guard_rendered
    assert "*CycE*" not in guard_rendered
    assert "*E2f1*" not in guard_rendered
    assert "*Gcm*" not in guard_rendered
    assert "*Hh2*" not in guard_rendered
    assert "*Mad*" not in guard_rendered
    assert "*MyCycE*" not in guard_rendered
    assert "*Nkd*" not in guard_rendered
    assert "*Otd*" not in guard_rendered
    assert "*Pan*" not in guard_rendered
    assert "*Pax*" not in guard_rendered
    assert "*MyPax*" not in guard_rendered
    assert "*Ptc*" not in guard_rendered
    assert "*Rbf*" not in guard_rendered
    assert "*CD3*" not in guard_rendered
    assert "*Smo*" not in guard_rendered
    assert "*Tin*" not in guard_rendered
    assert "*Tsh*" not in guard_rendered
    assert "*Ubx*" not in guard_rendered
    assert "*Wnt2*" not in guard_rendered
    assert "*CD20*" not in guard_rendered
    assert "*Zfh1* expression in GFP-CD8+ cells." in guard_rendered
    assert "*AbdA*" not in guard_rendered
    assert "*AbdB*" not in guard_rendered
    assert "*Antp*" not in guard_rendered
    assert "*Awh*" not in guard_rendered
    assert "*Bcd*" not in guard_rendered
    assert "*GFP*-CD8+" not in guard_rendered
    assert "A shift of \u22125 mV altered fkh expression in flies." in guard_rendered
    assert "A shift of 5 mV altered *fkh* expression in fl ies." in guard_rendered


def test_prev_hyphenated_continuation_line_and_grobid_multipage_front_hints():
    # GROBID TEI with italic title, italic abstract, and multi-page coords.
    grobid_md = (
        "# Regulation of dpp in flies\n\n"
        "We show that wg regulates wing discs across larval stages in flies.\n\n"
        "## Results\n\n"
        "First page begins with morphogenesis of embryos. "
        "Second page continues with hh signaling in discs.\n"
    )
    grobid_art = SourceArtifact.from_text("grobid", grobid_md)
    tei = b"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
      <teiHeader><fileDesc><titleStmt>
        <title coords="1,10,10,100,12">Regulation of <hi rend="italic">dpp</hi> in flies</title>
      </titleStmt></fileDesc>
      <profileDesc><abstract>
        <p coords="1,10,40,100,20">We show that <hi rend="italic">wg</hi> regulates wing discs across larval stages in flies.</p>
      </abstract></profileDesc></teiHeader>
      <text><body><div>
        <head coords="1,10,80,100,12">Results</head>
        <p coords="1,10,100,100,20;2,10,10,100,20">First page begins with morphogenesis of embryos. Second page continues with hh signaling in discs.</p>
      </div></body></text>
    </TEI>"""
    style = {
        "schema": "pdfx-native-style",
        "contract_version": "native-style-v1",
        "source": "grobid",
        "status": "available",
        "pages": [
            {
                "page_no": 1,
                "lines": [
                    {"native_id": "p1-plain-hyph", "text": "First page begins with morpho-", "italic_spans": []},
                    {"native_id": "p1-cont-plain", "text": "genesis of embryos.", "italic_spans": []},
                ],
            },
            {
                "page_no": 2,
                "lines": [
                    {"native_id": "p2-hyph", "text": "Second page con-", "italic_spans": []},
                    {
                        "native_id": "p2-cont-italic",
                        "text": "tinues with hh signaling in discs.",
                        "italic_spans": [{"start": 12, "end": 14, "styles": ["AdvOT.I"]}],
                    },
                ],
            },
        ],
    }
    native = _native("grobid", grobid_art, tei, style)
    skeleton = build_document_skeleton(grobid_art, native)
    rendered, _audit_result, _events = project_native_emphasis(
        grobid_md,
        _audit(grobid_art),
        {"grobid": skeleton},
        {"grobid": grobid_art},
    )
    assert "# Regulation of *dpp* in flies" in rendered
    assert "We show that *wg* regulates wing discs" in rendered
    assert "with *hh* signaling in discs." in rendered


def test_containment_handles_reverse_paragraph_split_and_abstains_on_exact_collision():
    # Reverse split: one Marker paragraph containing both *dpp* and *wg* splits
    # into two final paragraphs; both claims project deterministically.
    donor_md = (
        "# Title\n\n## Results\n\n"
        "Alpha experiments quantified dpp expression in wing discs. "
        "Beta experiments quantified wg expression in leg discs.\n"
    )
    final_md = (
        "# Title\n\n## Results\n\n"
        "Alpha experiments quantified dpp expression in wing discs.\n\n"
        "Beta experiments quantified wg expression in leg discs.\n"
    )
    donor_art = SourceArtifact.from_text("marker", donor_md)
    final_art = SourceArtifact.from_text("grobid", final_md)
    native = _native(
        "marker",
        donor_art,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {"id": "/page/0/Title/0", "block_type": "Title", "html": "<h1>Title</h1>"},
                    {"id": "/page/0/SectionHeader/1", "block_type": "SectionHeader", "html": "<h2>Results</h2>"},
                    {
                        "id": "/page/0/Text/2",
                        "block_type": "Text",
                        "html": (
                            "<p>Alpha experiments quantified <i>dpp</i> expression in wing discs. "
                            "Beta experiments quantified <i>wg</i> expression in leg discs.</p>"
                        ),
                    },
                ],
            }],
        },
    )
    rendered, _audit_result, events = project_native_emphasis(
        final_md,
        _audit(final_art),
        {"marker": build_document_skeleton(donor_art, native)},
        {"marker": donor_art},
        style_selection_resolver=None,
    )
    assert "Alpha experiments quantified *dpp* expression in wing discs." in rendered
    assert "Beta experiments quantified *wg* expression in leg discs." in rendered
    assert not any(event.get("unit_pair_ambiguous") is True for event in events)

    # Exact-vs-superstring collision: two identical donor sentences (first with
    # *dpp*), output has one exact match and one superstring -> must NOT pair
    # unambiguously onto the superstring.
    dup_donor_md = (
        "# Title\n\n## Results\n\n"
        "Shared sentence describing dpp expression in larvae.\n\n"
        "Shared sentence describing dpp expression in larvae.\n"
    )
    dup_final_md = (
        "# Title\n\n## Results\n\n"
        "Shared sentence describing dpp expression in larvae.\n\n"
        "Context prefix. Shared sentence describing dpp expression in larvae. Context suffix.\n"
    )
    dup_donor_art = SourceArtifact.from_text("marker", dup_donor_md)
    dup_final_art = SourceArtifact.from_text("grobid", dup_final_md)
    dup_native = _native(
        "marker",
        dup_donor_art,
        {
            "block_type": "Document",
            "children": [{
                "block_type": "Page",
                "children": [
                    {"id": "/page/0/Title/0", "block_type": "Title", "html": "<h1>Title</h1>"},
                    {"id": "/page/0/SectionHeader/1", "block_type": "SectionHeader", "html": "<h2>Results</h2>"},
                    {"id": "/page/0/Text/2", "block_type": "Text", "html": "<p>Shared sentence describing <i>dpp</i> expression in larvae.</p>"},
                    {"id": "/page/0/Text/3", "block_type": "Text", "html": "<p>Shared sentence describing dpp expression in larvae.</p>"},
                ],
            }],
        },
    )
    dup_rendered, _dup_audit, _dup_events = project_native_emphasis(
        dup_final_md,
        _audit(dup_final_art),
        {"marker": build_document_skeleton(dup_donor_art, dup_native)},
        {"marker": dup_donor_art},
        style_selection_resolver=None,
    )
    assert "Context prefix. Shared sentence describing *dpp*" not in dup_rendered

    # Reverse split also routes source_markdown-only claims (protected=False)
    # when Marker has no native HTML structure.
    md_only_donor = SourceArtifact.from_text(
        "marker",
        (
            "# Title\n\n## Results\n\n"
            "Alpha experiments quantified *dpp* expression in wing discs. "
            "Beta experiments quantified *wg* expression in leg discs.\n"
        ),
    )
    rendered_md_only, _audit_md_only, events_md_only = project_native_emphasis(
        final_md,
        _audit(final_art),
        {"marker": build_document_skeleton(md_only_donor, None)},
        {"marker": md_only_donor},
        style_selection_resolver=None,
    )
    assert "Alpha experiments quantified *dpp* expression in wing discs." in rendered_md_only
    assert "Beta experiments quantified *wg* expression in leg discs." in rendered_md_only
    assert not any(
        e.get("reason") == "final_unit_pair_ambiguous" for e in events_md_only
    )
