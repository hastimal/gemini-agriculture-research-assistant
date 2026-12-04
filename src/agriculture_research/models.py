"""Typed Pydantic v2 domain models for evidence-grounded agricultural research."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceType(StrEnum):
    """Source categories ordered by agricultural source authority policy."""

    USDA_ARS = "usda_ars"
    FAO = "fao"
    GOVERNMENT_AGENCY = "government_agency"
    LAND_GRANT_EXTENSION = "land_grant_extension"
    WEATHER_CLIMATE_AGENCY = "weather_climate_agency"
    PEER_REVIEWED = "peer_reviewed"
    RESEARCH_INSTITUTION = "research_institution"
    OTHER_WEB = "other_web"


SOURCE_AUTHORITY_PRIORITY: dict[SourceType, int] = {
    SourceType.USDA_ARS: 1,
    SourceType.FAO: 2,
    SourceType.GOVERNMENT_AGENCY: 3,
    SourceType.LAND_GRANT_EXTENSION: 4,
    SourceType.WEATHER_CLIMATE_AGENCY: 5,
    SourceType.PEER_REVIEWED: 6,
    SourceType.RESEARCH_INSTITUTION: 7,
    SourceType.OTHER_WEB: 8,
}

SOURCE_TYPE_LABELS: dict[SourceType, str] = {
    SourceType.USDA_ARS: "USDA / USDA-ARS",
    SourceType.FAO: "FAO (UN Food & Agriculture Organization)",
    SourceType.GOVERNMENT_AGENCY: "State or National Agricultural Agency",
    SourceType.LAND_GRANT_EXTENSION: "Land-Grant University / Extension Program",
    SourceType.WEATHER_CLIMATE_AGENCY: "NOAA / Weather & Climate Agency",
    SourceType.PEER_REVIEWED: "Peer-Reviewed Agricultural Research",
    SourceType.RESEARCH_INSTITUTION: "Reputable Research Institution",
    SourceType.OTHER_WEB: "General Web Source",
}


class VerificationStatus(StrEnum):
    """Deterministic verification status for every agricultural research claim."""

    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class StepStatus(StrEnum):
    """Execution status of an individual workflow stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


class ClaimCategory(StrEnum):
    """Classification of claims used to enforce safety rules on high-stakes prescriptions."""

    IRRIGATION_STRATEGY = "irrigation_strategy"
    SOIL_WATER_DYNAMICS = "soil_water_dynamics"
    PHYSIOLOGICAL_RESPONSE = "physiological_response"
    LOCAL_DIAGNOSTICS = "local_diagnostics"
    DOSAGE_OR_CHEMICAL = "dosage_or_chemical"
    FIXED_SCHEDULE_PRESCRIPTION = "fixed_schedule_prescription"
    GENERAL_AGRONOMY = "general_agronomy"


class AgriculturalContext(BaseModel):
    """Structured agronomic context separating explicitly provided facts from inferred context."""

    model_config = ConfigDict(extra="forbid")

    crop: str | None = None
    variety: str | None = None
    location: str | None = None
    climate: str | None = None
    soil_type: str | None = None
    growth_stage: str | None = None
    observed_condition: str | None = None
    management_objective: str | None = None
    timeframe: str | None = None
    constraints: list[str] = Field(default_factory=list)
    provided_facts: list[str] = Field(default_factory=list)
    inferred_context: list[str] = Field(default_factory=list)

    @field_validator(
        "crop",
        "variety",
        "location",
        "climate",
        "soil_type",
        "growth_stage",
        "observed_condition",
        "management_objective",
        "timeframe",
        mode="before",
    )
    @classmethod
    def _clean_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @field_validator("constraints", "provided_facts", "inferred_context", mode="before")
    @classmethod
    def _clean_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = [part.strip() for part in value.split(",") if part.strip()]
            return items
        if isinstance(value, list):
            seen: list[str] = []
            for item in value:
                s = str(item).strip()
                if s and s not in seen:
                    seen.append(s)
            return seen
        return []


class CropResearchRequest(BaseModel):
    """Input request for an agricultural research investigation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=5, max_length=2000)
    context_overrides: AgriculturalContext | None = None
    mode: Literal["auto", "demo", "live"] = "auto"
    max_questions: int = Field(default=4, ge=1, le=8)

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        if value is None:
            raise ValueError("Research question cannot be empty.")
        cleaned = " ".join(str(value).strip().split())
        if len(cleaned) < 5:
            raise ValueError("Research question must be at least 5 characters long.")
        return cleaned


class ResearchQuestion(BaseModel):
    """Focused, non-duplicative sub-question generated during research planning."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    focus_area: str
    rationale: str
    priority: int = Field(default=1, ge=1, le=10)


class SearchQuery(BaseModel):
    """Search query paired with a decomposed research question and source-priority hints."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question_id: str
    query: str
    preferred_domains: list[str] = Field(default_factory=list)
    rationale: str = ""


class MissingInformation(BaseModel):
    """Local field or environmental variable needed before applying research findings."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    field_name: str
    description: str
    why_it_matters: str
    how_to_collect: str
    importance: Literal["critical", "important", "helpful"] = "important"


class ResearchPlan(BaseModel):
    """Complete planner output combining context, decomposed questions, queries, and gaps."""

    model_config = ConfigDict(extra="forbid")

    context: AgriculturalContext
    research_questions: list[ResearchQuestion] = Field(default_factory=list)
    search_queries: list[SearchQuery] = Field(default_factory=list)
    missing_information: list[MissingInformation] = Field(default_factory=list)


class SourceRecord(BaseModel):
    """Normalized source record capturing full provenance and authority classification."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    title: str
    canonical_url: str
    raw_urls: list[str] = Field(default_factory=list)
    publisher: str
    source_type: SourceType
    authority_tier: int = Field(ge=1, le=8)
    publication_date: str | None = None
    retrieval_date: str = Field(default_factory=lambda: date.today().isoformat())
    geographic_scope: str = "General / Unspecified"
    crop_applicability: list[str] = Field(default_factory=list)
    supporting_snippets: list[str] = Field(default_factory=list)
    grounding_metadata: dict[str, Any] = Field(default_factory=dict)
    duplicate_count: int = Field(default=1, ge=1)


class EvidenceItem(BaseModel):
    """Normalized piece of evidence strictly separating retrieved fact from model interpretation."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    source_id: str
    question_ids: list[str] = Field(default_factory=list)
    query_ids: list[str] = Field(default_factory=list)
    extracted_fact: str
    direct_snippet: str | None = None
    model_interpretation: str | None = None
    stance: Literal["supports", "qualifies", "conflicts"] = "supports"
    topic_tags: list[str] = Field(default_factory=list)
    geographic_relevance: str = "General"
    crop_stage_relevance: str = "General"
    publication_year: int | None = None


class ResearchClaim(BaseModel):
    """Candidate agronomic or management claim evaluated deterministically against evidence."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    statement: str
    question_id: str | None = None
    category: ClaimCategory = ClaimCategory.GENERAL_AGRONOMY
    candidate_evidence_ids: list[str] = Field(default_factory=list)
    candidate_source_ids: list[str] = Field(default_factory=list)
    is_prescription_instruction: bool = False


class ClaimAssessment(BaseModel):
    """Deterministic verification outcome for a candidate ResearchClaim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_statement: str
    category: ClaimCategory
    status: VerificationStatus
    supporting_source_ids: list[str] = Field(default_factory=list)
    conflicting_source_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    alignment_score: float = Field(default=0.0, ge=0.0, le=1.0)
    authority_tier_best: int | None = None
    authority_assessment: str = ""
    recency_assessment: str = ""
    geographic_relevance: str = ""
    crop_stage_relevance: str = ""
    exact_support_rationale: str = ""
    conflict_note: str | None = None
    missing_evidence_note: str | None = None
    allow_as_established_finding: bool = False


class GroundedFinding(BaseModel):
    """Verified finding with inline source citations included in the grounded answer."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    finding_text: str
    status: VerificationStatus
    source_ids: list[str] = Field(default_factory=list)
    caveat: str | None = None


class WorkflowStep(BaseModel):
    """Execution timing, status, and item counts for a single workflow stage."""

    model_config = ConfigDict(extra="forbid")

    step_key: str
    label: str
    status: StepStatus = StepStatus.PENDING
    duration_ms: float = 0.0
    counts: dict[str, int] = Field(default_factory=dict)
    detail: str | None = None
    error: str | None = None


class WorkflowTrace(BaseModel):
    """End-to-end execution trace surfaced in CLI and Streamlit observability views."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    trace_id: str | None = None
    mode: Literal["demo", "live"] = "demo"
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_duration_ms: float = 0.0
    steps: list[WorkflowStep] = Field(default_factory=list)
    totals: dict[str, int] = Field(default_factory=dict)


class GroundedResearchResponse(BaseModel):
    """Complete evidence-grounded response returned to CLI, ADK, or Streamlit callers."""

    model_config = ConfigDict(extra="forbid")

    request: CropResearchRequest
    context: AgriculturalContext
    research_questions: list[ResearchQuestion] = Field(default_factory=list)
    search_queries: list[SearchQuery] = Field(default_factory=list)
    executed_web_queries: list[str] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    claims: list[ResearchClaim] = Field(default_factory=list)
    claim_assessments: list[ClaimAssessment] = Field(default_factory=list)
    summary: str
    key_findings: list[GroundedFinding] = Field(default_factory=list)
    model_synthesis: list[str] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    unknown_or_unverified: list[str] = Field(default_factory=list)
    missing_information: list[MissingInformation] = Field(default_factory=list)
    next_questions: list[str] = Field(default_factory=list)
    professional_consultation_matters: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    responsible_use_notice: str
    mode_used: Literal["demo", "live"] = "demo"
    warnings: list[str] = Field(default_factory=list)
    trace: WorkflowTrace
