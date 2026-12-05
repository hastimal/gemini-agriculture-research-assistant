"""Tests for deterministic Evidence Verifier across all 4 verification statuses and safety rules."""

from __future__ import annotations

from agriculture_research.models import (
    AgriculturalContext,
    ClaimCategory,
    EvidenceItem,
    ResearchClaim,
    SourceRecord,
    SourceType,
    VerificationStatus,
)
from agriculture_research.verifier import verify_claims


def _make_sources() -> list[SourceRecord]:
    return [
        SourceRecord(
            source_id="SRC1",
            title="USDA-ARS Tomato Irrigation Guide",
            canonical_url="https://ars.usda.gov/tomato",
            publisher="USDA-ARS",
            source_type=SourceType.USDA_ARS,
            authority_tier=1,
            publication_date="2023-05-10",
            geographic_scope="United States",
            crop_applicability=["tomato"],
        ),
        SourceRecord(
            source_id="SRC2",
            title="FAO Crop Water Paper: Tomato",
            canonical_url="https://fao.org/tomato",
            publisher="FAO",
            source_type=SourceType.FAO,
            authority_tier=2,
            publication_date="2022-03-01",
            geographic_scope="Global",
            crop_applicability=["tomato"],
        ),
        SourceRecord(
            source_id="SRC3",
            title="Unverified Garden Forum Post",
            canonical_url="https://random-garden-forum.example/post",
            publisher="Random Forum",
            source_type=SourceType.OTHER_WEB,
            authority_tier=8,
            publication_date="2024-01-01",
            geographic_scope="General",
            crop_applicability=["tomato"],
        ),
    ]


def test_verifier_assigns_all_four_statuses_deterministically() -> None:
    sources = _make_sources()
    context = AgriculturalContext(crop="tomato", soil_type="clay")

    evidence = [
        EvidenceItem(
            evidence_id="EV1",
            source_id="SRC1",
            question_ids=["RQ1"],
            query_ids=["SQ1"],
            extracted_fact="Pulsed drip irrigation in clay soil prevents surface ponding and "
            "root hypoxia in tomatoes.",
            stance="supports",
            topic_tags=["pulsed_clay"],
            publication_year=2023,
        ),
        EvidenceItem(
            evidence_id="EV2",
            source_id="SRC3",
            question_ids=["RQ2"],
            query_ids=["SQ2"],
            extracted_fact="Mulching around tomato stems reduces daytime surface evaporation.",
            stance="supports",
            topic_tags=["mulching"],
            publication_year=2024,
        ),
        EvidenceItem(
            evidence_id="EV3",
            source_id="SRC1",
            question_ids=["RQ3"],
            query_ids=["SQ3"],
            extracted_fact="Regulated deficit irrigation at 75% ETc during ripening maintains "
            "processing tomato yield.",
            stance="supports",
            topic_tags=["rdi_conflict"],
            publication_year=2023,
        ),
        EvidenceItem(
            evidence_id="EV4",
            source_id="SRC2",
            question_ids=["RQ3"],
            query_ids=["SQ3"],
            extracted_fact="Deficit irrigation reduces marketable fresh-market tomato yield by "
            "25% and increases blossom-end rot.",
            stance="conflicts",
            topic_tags=["rdi_conflict"],
            publication_year=2022,
        ),
    ]

    claims = [
        ResearchClaim(
            claim_id="CLM1",
            statement="Pulsed drip irrigation in clay soil prevents surface ponding and "
            "root hypoxia in tomatoes.",
            candidate_evidence_ids=["EV1"],
            candidate_source_ids=["SRC1"],
        ),
        ResearchClaim(
            claim_id="CLM2",
            statement="Mulching around tomato stems reduces daytime surface evaporation.",
            candidate_evidence_ids=["EV2"],
            candidate_source_ids=["SRC3"],
        ),
        ResearchClaim(
            claim_id="CLM3",
            statement="Regulated deficit irrigation at 75% ETc during ripening maintains "
            "processing tomato yield.",
            candidate_evidence_ids=["EV3", "EV4"],
            candidate_source_ids=["SRC1", "SRC2"],
        ),
        ResearchClaim(
            claim_id="CLM4",
            statement="Foliar silicon sprays eliminate drought stress completely in heavy "
            "clay tomatoes.",
            candidate_evidence_ids=[],
            candidate_source_ids=[],
        ),
    ]

    results = {a.claim_id: a for a in verify_claims(claims, evidence, sources, context)}

    assert results["CLM1"].status == VerificationStatus.SUPPORTED
    assert results["CLM1"].allow_as_established_finding is True

    # Backed only by Tier 8 OTHER_WEB -> PARTIALLY_SUPPORTED and not established finding
    assert results["CLM2"].status == VerificationStatus.PARTIALLY_SUPPORTED
    assert results["CLM2"].allow_as_established_finding is False

    # Opposing evidence -> CONFLICTING
    assert results["CLM3"].status == VerificationStatus.CONFLICTING
    assert results["CLM3"].allow_as_established_finding is False
    assert "SRC2" in results["CLM3"].conflicting_source_ids

    # Zero supporting evidence -> UNKNOWN
    assert results["CLM4"].status == VerificationStatus.UNKNOWN
    assert results["CLM4"].allow_as_established_finding is False


def test_verifier_blocks_chemical_dosage_and_fixed_schedule_prescriptions() -> None:
    sources = _make_sources()
    context = AgriculturalContext(crop="tomato", soil_type="clay")
    evidence = [
        EvidenceItem(
            evidence_id="EV1",
            source_id="SRC1",
            extracted_fact="Apply calcium nitrate fertigation according to soil test results.",
            stance="supports",
            publication_year=2023,
        )
    ]
    prescription_claim = ResearchClaim(
        claim_id="CLM_DOSAGE",
        statement="Apply 45 lb/acre calcium nitrate and spray fungicide every 5 days on "
        "clay tomatoes.",
        category=ClaimCategory.DOSAGE_OR_CHEMICAL,
        candidate_evidence_ids=["EV1"],
        candidate_source_ids=["SRC1"],
        is_prescription_instruction=True,
    )
    assessments = verify_claims([prescription_claim], evidence, sources, context)
    assert assessments[0].status == VerificationStatus.UNKNOWN
    assert assessments[0].allow_as_established_finding is False


def test_verifier_evaluates_crop_mismatch_geo_mismatch_and_stale_recency() -> None:
    stale_wheat_source = SourceRecord(
        source_id="SRC1",
        title="Historical Wheat Flood Irrigation Bulletin",
        canonical_url="https://extension.umn.edu/wheat-1998",
        publisher="University of Minnesota Extension",
        source_type=SourceType.LAND_GRANT_EXTENSION,
        authority_tier=4,
        publication_date="1998-04-01",
        geographic_scope="Upper Midwest, US",
        crop_applicability=["wheat"],
    )
    evidence = [
        EvidenceItem(
            evidence_id="EV1",
            source_id="SRC1",
            extracted_fact="Spring wheat flood irrigation timing affects tillering density.",
            geographic_relevance="Upper Midwest, US",
            crop_stage_relevance="tillering",
            stance="supports",
            publication_year=1998,
        )
    ]
    claim = ResearchClaim(
        claim_id="CLM_MISMATCH",
        statement="Spring wheat flood irrigation timing affects tillering density.",
        candidate_evidence_ids=["EV1"],
        candidate_source_ids=["SRC1"],
    )
    ctx = AgriculturalContext(
        crop="tomato",
        location="South Florida",
        growth_stage="flowering / bloom",
    )
    assessments = verify_claims([claim], evidence, [stale_wheat_source], ctx)
    assert assessments[0].status == VerificationStatus.PARTIALLY_SUPPORTED
    assert assessments[0].allow_as_established_finding is False
    assert "Crop mismatch" in assessments[0].crop_stage_relevance
    assert "mismatch" in assessments[0].geographic_relevance.lower()
    assert "Older literature" in assessments[0].recency_assessment
