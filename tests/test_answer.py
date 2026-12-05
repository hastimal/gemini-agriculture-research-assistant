"""Tests for Answer Composer: citation preservation, unsupported-claim suppression, and safety."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from agriculture_research.answer import (
    GeminiAnswerSynthesisBackend,
    build_evidence_table_rows,
    compose_grounded_response,
)
from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    AgriculturalContext,
    ClaimAssessment,
    ClaimCategory,
    CropResearchRequest,
    MissingInformation,
    ResearchClaim,
    SourceRecord,
    SourceType,
    VerificationStatus,
    WorkflowTrace,
)


@pytest.mark.asyncio
async def test_answer_composer_preserves_citations_and_suppresses_unknown_claims() -> None:
    req = CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    ctx = AgriculturalContext(crop="tomato", soil_type="clay", observed_condition="drought stress")
    sources = [
        SourceRecord(
            source_id="SRC1",
            title="UC ANR Clay Drip Bulletin",
            canonical_url="https://ucanr.edu/clay-drip",
            publisher="UC ANR Extension",
            source_type=SourceType.LAND_GRANT_EXTENSION,
            authority_tier=4,
            publication_date="2023-08-01",
        ),
        SourceRecord(
            source_id="SRC2",
            title="FAO Tomato Water Guide",
            canonical_url="https://fao.org/tomato",
            publisher="FAO",
            source_type=SourceType.FAO,
            authority_tier=2,
            publication_date="2021-06-15",
        ),
    ]
    claims = [
        ResearchClaim(claim_id="CLM1", statement="Pulsed drip prevents clay runoff"),
        ResearchClaim(claim_id="CLM2", statement="RDI maintains yield across all tomato markets"),
        ResearchClaim(
            claim_id="CLM3",
            statement="Water exactly every 2 days for 60 minutes without soil sensors",
            category=ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION,
            is_prescription_instruction=True,
        ),
    ]
    assessments = [
        ClaimAssessment(
            claim_id="CLM1",
            claim_statement="Pulsed drip prevents clay runoff",
            category=ClaimCategory.IRRIGATION_STRATEGY,
            status=VerificationStatus.SUPPORTED,
            supporting_source_ids=["SRC1"],
            alignment_score=0.92,
            exact_support_rationale="Supported by UC ANR.",
            allow_as_established_finding=True,
        ),
        ClaimAssessment(
            claim_id="CLM2",
            claim_statement="RDI maintains yield across all tomato markets",
            category=ClaimCategory.PHYSIOLOGICAL_RESPONSE,
            status=VerificationStatus.CONFLICTING,
            supporting_source_ids=["SRC1"],
            conflicting_source_ids=["SRC2"],
            alignment_score=0.78,
            conflict_note="Fresh-market tomatoes suffer 15–35% marketable yield reduction.",
            allow_as_established_finding=False,
        ),
        ClaimAssessment(
            claim_id="CLM3",
            claim_statement="Water exactly every 2 days for 60 minutes without soil sensors",
            category=ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION,
            status=VerificationStatus.UNKNOWN,
            alignment_score=0.0,
            missing_evidence_note="Suppressed site-blind schedule prescription.",
            allow_as_established_finding=False,
        ),
    ]
    missing = [
        MissingInformation(
            item_id="MI1",
            field_name="growth_stage",
            description="Current tomato growth stage",
            why_it_matters="Flowering is sensitive to deficit",
            how_to_collect="Field scouting",
            importance="critical",
        )
    ]

    response = await compose_grounded_response(
        request=req,
        context=ctx,
        research_questions=[],
        search_queries=[],
        executed_web_queries=[],
        sources=sources,
        evidence_items=[],
        claims=claims,
        claim_assessments=assessments,
        missing_information=missing,
        mode_used="demo",
        warnings=[],
        trace=WorkflowTrace(run_id="test_run_1", mode="demo"),
    )

    assert len(response.key_findings) == 1
    assert "[SRC1]" in response.key_findings[0].finding_text
    assert all("60 minutes" not in f.finding_text for f in response.key_findings)
    assert len(response.conflicting_findings) == 1
    assert "[SRC2]" in response.conflicting_findings[0]
    assert len(response.unknown_or_unverified) == 1
    assert "not an autonomous agronomist" in response.responsible_use_notice.lower()

    rows = build_evidence_table_rows(response)
    assert len(rows) == 3
    assert rows[0]["status"] == "SUPPORTED"
    assert rows[1]["status"] == "CONFLICTING"
    assert rows[2]["status"] == "UNKNOWN"


@pytest.mark.asyncio
async def test_gemini_synthesis_backend_rejects_fabricated_source_ids_and_prescriptions() -> None:
    req = CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="live")
    ctx = AgriculturalContext(crop="tomato")
    sources = [
        SourceRecord(
            source_id="SRC1",
            title="USDA Tomato Study",
            canonical_url="https://ars.usda.gov/tomato",
            publisher="USDA-ARS",
            source_type=SourceType.USDA_ARS,
            authority_tier=1,
        )
    ]

    class _FabricatingModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            # Cites non-existent [SRC99] -> must be rejected!
            bad = {
                "summary": "Research shows drip works well [SRC1, SRC99].",
                "model_synthesis": ["Use sensors [SRC1]."],
            }
            return SimpleNamespace(text=json.dumps(bad), parsed=None)

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FabricatingModels()))
    backend = GeminiAnswerSynthesisBackend(
        client=fake_client,  # type: ignore[arg-type]
        settings=Settings(GEMINI_API_KEY="AIza" + "FakeTestKey999999999"),
    )
    from agriculture_research.models import GroundedFinding

    res = await backend.synthesize_narrative(
        request=req,
        context=ctx,
        findings=[
            GroundedFinding(
                claim_id="CLM1",
                finding_text="Drip works [SRC1].",
                status=VerificationStatus.SUPPORTED,
                source_ids=["SRC1"],
            )
        ],
        conflicts=[],
        missing=[],
        sources=sources,
    )
    assert res is None

    class _PrescribingModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            bad_dosage = {
                "summary": "Apply 50 lb/acre nitrogen and spray every 7 days [SRC1].",
                "model_synthesis": ["Follow fixed dosage."],
            }
            return SimpleNamespace(text=json.dumps(bad_dosage), parsed=None)

    backend_dosage = GeminiAnswerSynthesisBackend(
        client=SimpleNamespace(aio=SimpleNamespace(models=_PrescribingModels())),  # type: ignore[arg-type]
        settings=Settings(GEMINI_API_KEY="AIza" + "FakeTestKey999999999"),
    )
    res_dosage = await backend_dosage.synthesize_narrative(
        request=req,
        context=ctx,
        findings=[
            GroundedFinding(
                claim_id="CLM1",
                finding_text="Drip works [SRC1].",
                status=VerificationStatus.SUPPORTED,
                source_ids=["SRC1"],
            )
        ],
        conflicts=[],
        missing=[],
        sources=sources,
    )
    assert res_dosage is None
