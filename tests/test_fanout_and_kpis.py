"""Tests for Query Fan-Out grouping, KPI calculations, Evidence filtering, and exports."""

from __future__ import annotations

import json

import pytest

from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.evidence import derive_claims_from_evidence
from agriculture_research.models import (
    CropResearchRequest,
    EvidenceItem,
    ResearchQuestion,
    SourceType,
    StepStatus,
    VerificationStatus,
    compute_run_kpis,
)
from agriculture_research.retrieval import classify_agricultural_source
from agriculture_research.ui.evidence import filter_and_sort_sources, paginate_items
from agriculture_research.ui.fanout import (
    build_fanout_table_rows,
    filter_fanout_records,
    synthesize_fanout_records,
)
from agriculture_research.ui.state import (
    build_citation_mapping_rows,
    build_evidence_export_rows,
    build_sources_export_rows,
    export_run_json,
    rows_to_csv,
)
from agriculture_research.ui.verification import (
    build_verification_compact_rows,
    filter_claim_assessments,
)
from agriculture_research.workflow import ResearchWorkflow


@pytest.mark.asyncio
async def test_query_fanout_grouping_and_accurate_separate_kpi_counts() -> None:
    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    workflow = ResearchWorkflow(settings=settings)
    response = await workflow.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo"))

    assert len(response.query_executions) == len(response.search_queries)
    for qe in response.query_executions:
        assert qe.research_question != ""
        assert qe.status == StepStatus.COMPLETED
        assert qe.source_count >= 1
        assert len(qe.deduplicated_source_ids) >= 1
        assert qe.grounding_status == "fixture"

    kpis = compute_run_kpis(response)
    assert kpis.research_questions == len(response.research_questions)
    assert kpis.search_queries == len(response.search_queries)
    assert kpis.sources_retrieved >= kpis.sources_deduplicated
    assert kpis.sources_deduplicated == len(response.sources)
    assert kpis.evidence_items == len(response.evidence_items)

    # Separate verification counts must sum cleanly to total evaluated claims
    status_sum = (
        kpis.supported_claims
        + kpis.partially_supported_claims
        + kpis.conflicting_claims
        + kpis.unknown_claims
    )
    assert status_sum == kpis.claims_total
    assert kpis.supported_claims == 4
    assert kpis.partially_supported_claims == 1
    assert kpis.conflicting_claims == 1
    assert kpis.unknown_claims == 1
    assert kpis.suppressed_unsafe_claims >= 1

    # Fan-out filtering & table rows
    records = synthesize_fanout_records(response)
    first_qid = response.research_questions[0].question_id
    by_q = filter_fanout_records(records, question_filter=first_qid)
    assert all(r.question_id == first_qid for r in by_q)
    by_text = filter_fanout_records(records, search_text="clay")
    assert len(by_text) >= 1
    table_rows = build_fanout_table_rows(records)
    assert len(table_rows) == len(records)
    csv_text = rows_to_csv(table_rows)
    assert "generated_query" in csv_text


def test_grounding_redirect_url_recognizes_institutional_publisher_in_title() -> None:
    redirect_url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AbCdEf12345"
    src_type, tier, publisher = classify_agricultural_source(
        redirect_url,
        "Deficit Irrigation of Tomatoes — ucanr.edu Cooperative Extension",
    )
    assert src_type == SourceType.LAND_GRANT_EXTENSION
    assert tier <= 5
    assert "Extension" in publisher or "UC" in publisher

    fao_type, fao_tier, _ = classify_agricultural_source(
        redirect_url,
        "FAO Irrigation and Drainage Paper 56 — fao.org",
    )
    assert fao_type == SourceType.FAO
    assert fao_tier == 2

    usda_type, usda_tier, _ = classify_agricultural_source(
        redirect_url,
        "USDA-ARS Water Management Research: Tomato Drip Scheduling (ars.usda.gov)",
    )
    assert usda_type == SourceType.USDA_ARS
    assert usda_tier == 1


def test_untagged_evidence_items_consolidate_into_multi_source_claim() -> None:
    ev1 = EvidenceItem(
        evidence_id="EV1",
        source_id="SRC1",
        question_ids=["RQ1"],
        query_ids=["SQ1"],
        extracted_fact=(
            "Subsurface drip irrigation at 25 cm depth reduces soil surface evaporation "
            "and maintains uniform root-zone moisture in heavy clay fields."
        ),
        stance="supports",
        topic_tags=[],
    )
    ev2 = EvidenceItem(
        evidence_id="EV2",
        source_id="SRC2",
        question_ids=["RQ1"],
        query_ids=["SQ1"],
        extracted_fact=(
            "Subsurface drip irrigation at 25 cm depth reduces soil surface evaporation "
            "and maintains uniform root-zone moisture in heavy clay fields."
        ),
        stance="supports",
        topic_tags=[],
    )
    rq = ResearchQuestion(
        question_id="RQ1",
        question="How does subsurface drip affect clay soil evaporation?",
        focus_area="soil_water",
        rationale="Assess subsurface drip.",
        priority=1,
    )
    claims = derive_claims_from_evidence([ev1, ev2], [rq])
    assert len(claims) == 1
    assert set(claims[0].candidate_source_ids) == {"SRC1", "SRC2"}
    assert set(claims[0].candidate_evidence_ids) == {"EV1", "EV2"}


@pytest.mark.asyncio
async def test_evidence_filters_sorting_pagination_and_exports() -> None:
    settings = Settings(GEMINI_API_KEY=None, AGRI_RESEARCH_MODE="demo")
    response = await ResearchWorkflow(settings=settings).run(
        CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    )

    all_auth = filter_and_sort_sources(response, sort_by="authority")
    assert len(all_auth) == len(response.sources)
    tiers = [s.authority_tier for s in all_auth]
    assert tiers == sorted(tiers)

    tier4_only = filter_and_sort_sources(response, authority_tier_filter="Tier 4")
    assert all(s.authority_tier == 4 for s in tier4_only)

    recency_sorted = filter_and_sort_sources(response, sort_by="recency")
    assert len(recency_sorted) == len(response.sources)

    rel_sorted = filter_and_sort_sources(response, search_text="clay", sort_by="relevance")
    assert len(rel_sorted) >= 1

    tier1_only = filter_and_sort_sources(response, authority_tier_filter="Tier 1")
    assert all(s.authority_tier == 1 for s in tier1_only)

    supported_only = filter_and_sort_sources(response, claim_status_filter="SUPPORTED")
    assert len(supported_only) >= 1

    # Pagination
    p1, page_idx, total_pages = paginate_items(all_auth, page=1, page_size=3)
    assert len(p1) == 3
    assert page_idx == 1
    assert total_pages == 3

    p_last, clamped_idx, _ = paginate_items(all_auth, page=99, page_size=3)
    assert clamped_idx == 3
    assert len(p_last) == 1

    # Verification filters
    suppressed = filter_claim_assessments(response.claim_assessments, status_filter="SUPPRESSED")
    assert len(suppressed) >= 1
    assert all(
        a.is_safety_suppressed
        or (not a.allow_as_established_finding and a.status != VerificationStatus.CONFLICTING)
        for a in suppressed
    )
    ver_rows = build_verification_compact_rows(suppressed)
    assert ver_rows[0]["safety_suppressed"] == "Yes"

    # Exports & valid canonical citation URLs
    src_rows = build_sources_export_rows(response)
    ev_rows = build_evidence_export_rows(response)
    cit_rows = build_citation_mapping_rows(response)
    assert all(str(r["canonical_url"]).startswith("https://") for r in src_rows)
    assert len(ev_rows) == len(response.evidence_items)
    assert len(cit_rows) >= len(response.claim_assessments)

    exported = json.loads(export_run_json(response))
    assert exported["trace"]["run_id"] == response.trace.run_id
