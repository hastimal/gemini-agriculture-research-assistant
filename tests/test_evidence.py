"""Tests for Evidence Aggregator: deduplication, mirror detection, and provenance separation."""

from __future__ import annotations

from agriculture_research.evidence import aggregate_evidence
from agriculture_research.models import (
    ResearchQuestion,
    SearchQuery,
    SourceRecord,
    SourceType,
)
from agriculture_research.retrieval import QueryRetrievalOutcome, RawRetrievedFinding


def test_aggregate_evidence_deduplicates_identical_urls_and_title_mirrors() -> None:
    q1 = SearchQuery(query_id="SQ1", question_id="RQ1", query="tomato irrigation")
    q2 = SearchQuery(query_id="SQ2", question_id="RQ2", query="tomato clay moisture")

    src_1a = SourceRecord(
        source_id="SQ1_C1",
        title="UC ANR Cooperative Extension: Irrigating Processing Tomatoes in Clay Soils",
        canonical_url="https://ucanr.edu/tomato-clay?utm_source=q1",
        publisher="UC ANR Extension",
        source_type=SourceType.LAND_GRANT_EXTENSION,
        authority_tier=4,
        publication_date="2023-05-01",
    )
    # Same URL with tracking query param
    src_1b = SourceRecord(
        source_id="SQ2_C1",
        title="UC ANR Cooperative Extension: Irrigating Processing Tomatoes in Clay Soils",
        canonical_url="https://www.ucanr.edu/tomato-clay/?fbclid=abc",
        publisher="UC ANR Extension",
        source_type=SourceType.LAND_GRANT_EXTENSION,
        authority_tier=4,
    )
    # Mirror print/PDF URL repeating the exact same publisher + title
    src_1_mirror = SourceRecord(
        source_id="SQ2_C2",
        title="UC ANR Cooperative Extension: Irrigating Processing Tomatoes in Clay Soils",
        canonical_url="https://ucanr.edu/tomato-clay/print-version.pdf",
        publisher="UC ANR Extension",
        source_type=SourceType.LAND_GRANT_EXTENSION,
        authority_tier=4,
    )

    out1 = QueryRetrievalOutcome(
        query=q1,
        executed_web_queries=["tomato irrigation extension"],
        sources=[src_1a],
        findings=[
            RawRetrievedFinding(
                extracted_fact="Pulsed drip cycles prevent surface runoff in clay soils.",
                direct_snippet="Use pulsed drip cycles to match low clay intake rates.",
                model_interpretation="Helps avoid ponding during drought recovery.",
                source_url="https://ucanr.edu/tomato-clay",
                source_title=src_1a.title,
                publisher_hint=src_1a.publisher,
                topic_tags=["pulsed_drip"],
            )
        ],
    )
    out2 = QueryRetrievalOutcome(
        query=q2,
        executed_web_queries=["tomato clay moisture extension"],
        sources=[src_1b, src_1_mirror],
        findings=[
            RawRetrievedFinding(
                extracted_fact="Pulsed drip cycles prevent surface runoff in clay soils.",
                direct_snippet="Use pulsed drip cycles to match low clay intake rates.",
                model_interpretation="Helps avoid ponding during drought recovery.",
                source_url="https://www.ucanr.edu/tomato-clay/",
                source_title=src_1b.title,
                publisher_hint=src_1b.publisher,
                topic_tags=["pulsed_drip"],
            )
        ],
    )

    questions = [
        ResearchQuestion(
            question_id="RQ1",
            question="How should drip be pulsed?",
            focus_area="irrigation",
            rationale="r1",
            priority=1,
        ),
        ResearchQuestion(
            question_id="RQ2",
            question="How does clay respond?",
            focus_area="soil",
            rationale="r2",
            priority=2,
        ),
    ]

    bundle = aggregate_evidence([out1, out2], questions)
    assert len(bundle.sources) == 1
    assert bundle.sources[0].source_id == "SRC1"
    assert bundle.sources[0].duplicate_count == 3
    assert bundle.duplicate_merges == 2

    assert len(bundle.evidence_items) == 1
    ev = bundle.evidence_items[0]
    assert ev.question_ids == ["RQ1", "RQ2"]
    assert ev.query_ids == ["SQ1", "SQ2"]
    assert ev.extracted_fact == "Pulsed drip cycles prevent surface runoff in clay soils."
    assert ev.model_interpretation == "Helps avoid ponding during drought recovery."
    assert ev.extracted_fact != ev.model_interpretation


def test_aggregate_evidence_handles_empty_outcomes_and_explicit_claims() -> None:
    from agriculture_research.models import ResearchClaim

    q1 = SearchQuery(query_id="SQ1", question_id="RQ1", query="tomato salinity")
    failed_outcome = QueryRetrievalOutcome(query=q1, error="Upstream 502 error")
    questions = [
        ResearchQuestion(
            question_id="RQ1",
            question="How does water salinity affect clay tomatoes?",
            focus_area="local_diagnostics",
            rationale="Salinity check",
            priority=1,
        )
    ]

    empty_bundle = aggregate_evidence([failed_outcome], questions)
    assert empty_bundle.sources == []
    assert empty_bundle.evidence_items == []
    assert len(empty_bundle.claims) == 1
    assert any("SQ1" in w for w in empty_bundle.warnings)

    explicit = [
        ResearchClaim(
            claim_id="CLM_CUSTOM",
            statement="Apply 25 lb/acre synthetic fertilizer daily",
            candidate_evidence_ids=["NON_EXISTENT"],
        )
    ]
    remapped_bundle = aggregate_evidence([failed_outcome], questions, explicit_claims=explicit)
    assert len(remapped_bundle.claims) == 1
    assert remapped_bundle.claims[0].is_prescription_instruction is True
    assert remapped_bundle.claims[0].candidate_evidence_ids == []
