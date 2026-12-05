"""Evidence-grounded crop research assistant built with Gemini, Google ADK, and Google Search."""

from agriculture_research.config import ConfigurationError, Settings, get_settings
from agriculture_research.models import (
    AgriculturalContext,
    ClaimAssessment,
    CropResearchRequest,
    EvidenceItem,
    GroundedResearchResponse,
    MissingInformation,
    QueryExecutionRecord,
    ResearchClaim,
    ResearchQuestion,
    RunKpiSummary,
    SearchQuery,
    SourceRecord,
    SourceType,
    VerificationStatus,
    WorkflowStep,
    WorkflowTrace,
    compute_run_kpis,
)
from agriculture_research.workflow import ResearchWorkflow

__version__ = "0.3.2"

__all__ = [
    "AgriculturalContext",
    "ClaimAssessment",
    "ConfigurationError",
    "CropResearchRequest",
    "EvidenceItem",
    "GroundedResearchResponse",
    "MissingInformation",
    "QueryExecutionRecord",
    "ResearchClaim",
    "ResearchQuestion",
    "ResearchWorkflow",
    "RunKpiSummary",
    "SearchQuery",
    "Settings",
    "SourceRecord",
    "SourceType",
    "VerificationStatus",
    "WorkflowStep",
    "WorkflowTrace",
    "__version__",
    "compute_run_kpis",
    "get_settings",
]
