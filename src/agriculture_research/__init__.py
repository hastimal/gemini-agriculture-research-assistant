"""Evidence-grounded crop research assistant built with Gemini, Google ADK, and Google Search."""

from agriculture_research.config import ConfigurationError, Settings, get_settings
from agriculture_research.models import (
    AgriculturalContext,
    ClaimAssessment,
    CropResearchRequest,
    EvidenceItem,
    GroundedResearchResponse,
    MissingInformation,
    ResearchClaim,
    ResearchQuestion,
    SearchQuery,
    SourceRecord,
    SourceType,
    VerificationStatus,
    WorkflowStep,
    WorkflowTrace,
)
from agriculture_research.workflow import ResearchWorkflow

__version__ = "0.1.0"

__all__ = [
    "AgriculturalContext",
    "ClaimAssessment",
    "ConfigurationError",
    "CropResearchRequest",
    "EvidenceItem",
    "GroundedResearchResponse",
    "MissingInformation",
    "ResearchClaim",
    "ResearchQuestion",
    "ResearchWorkflow",
    "SearchQuery",
    "Settings",
    "SourceRecord",
    "SourceType",
    "VerificationStatus",
    "WorkflowStep",
    "WorkflowTrace",
    "__version__",
    "get_settings",
]
