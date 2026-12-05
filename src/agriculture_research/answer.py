"""Answer Composer: grounded research synthesis with strict provenance and safety guardrails."""

from __future__ import annotations

import re
from typing import Any, Literal, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from agriculture_research.config import Settings, get_settings
from agriculture_research.evidence import classify_claim_category
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    ClaimAssessment,
    CropResearchRequest,
    EvidenceItem,
    GroundedFinding,
    GroundedResearchResponse,
    MissingInformation,
    ResearchClaim,
    ResearchQuestion,
    SearchQuery,
    SourceRecord,
    VerificationStatus,
    WorkflowTrace,
)
from agriculture_research.telemetry import workflow_span

RESPONSIBLE_USE_NOTICE = (
    "Responsible-Use Notice: This system is an educational and decision-support agricultural "
    "research assistant, NOT an autonomous agronomist or certified crop adviser. It synthesizes "
    "retrieved literature and does not guarantee crop yield, plant health, or economic outcomes. "
    "Never apply pesticide, fertilizer, chemical dosage, or operational irrigation changes based "
    "solely on AI output—always inspect field conditions directly, verify product labels and local "
    "regulations, and consult your local Cooperative Extension office or a Certified "
    "Crop Adviser (CCA)."
)


class AnswerSynthesisBackend(Protocol):
    """Optional synthesis backend interface for narrative summary and synthesis bullets."""

    async def synthesize_narrative(
        self,
        request: CropResearchRequest,
        context: AgriculturalContext,
        findings: list[GroundedFinding],
        conflicts: list[str],
        missing: list[MissingInformation],
        sources: list[SourceRecord],
    ) -> tuple[str, list[str]] | None:
        """Return (summary, model_synthesis_bullets) or None to use deterministic narrative."""


class _GeminiNarrativeSchema(BaseModel):
    summary: str
    model_synthesis: list[str] = Field(default_factory=list)


ANSWER_SYSTEM_INSTRUCTION = """You are a careful agricultural research synthesist.
Given ONLY verified findings, explicit conflicts, and missing local parameters:
1. Write a concise 3-4 sentence `summary` stating what trusted sources support, where findings
   conflict or depend on growth stage/soil conditions, and what local measurements remain missing.
2. Provide 2-3 `model_synthesis` bullets explaining how the verified findings connect across soil
   physics, crop physiology, and local monitoring.
Rules:
- Cite ONLY source IDs present in the input (e.g., [SRC1], [SRC2]). Never invent citations.
- NEVER prescribe chemical dosages, fertilizer rates, pesticide treatments, or rigid irrigation
schedules.
- Explicitly maintain uncertainty where status is PARTIALLY_SUPPORTED, CONFLICTING, or UNKNOWN.
"""


def format_inline_citations(source_ids: list[str]) -> str:
    """Format source IDs as inline bracketed references like `[SRC1, SRC2]`."""
    unique = [sid for sid in dict.fromkeys(source_ids) if sid]
    if not unique:
        return ""
    return f"[{', '.join(unique)}]"


class GeminiAnswerSynthesisBackend:
    """Gemini narrative composer validated against verified source IDs and prescription filters."""

    def __init__(
        self,
        client: genai.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        api_key = self._settings.resolved_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiAnswerSynthesisBackend.")
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def synthesize_narrative(
        self,
        request: CropResearchRequest,
        context: AgriculturalContext,
        findings: list[GroundedFinding],
        conflicts: list[str],
        missing: list[MissingInformation],
        sources: list[SourceRecord],
    ) -> tuple[str, list[str]] | None:
        if not findings and not conflicts:
            return None

        client = self._get_client()
        valid_ids = {s.source_id for s in sources}

        findings_block = "\n".join(f"- ({f.status.value}) {f.finding_text}" for f in findings)
        conflicts_block = "\n".join(f"- {c}" for c in conflicts) or "None"
        missing_block = "\n".join(f"- {m.field_name}: {m.description}" for m in missing[:5])

        prompt = (
            f"Question: {request.question}\n"
            f"Crop: {context.crop or 'unspecified'} | Soil: {context.soil_type or 'unspecified'} | "
            f"Condition: {context.observed_condition or 'unspecified'}\n"
            f"Valid Source IDs: {', '.join(sorted(valid_ids))}\n\n"
            f"Verified Findings:\n{findings_block}\n\n"
            f"Conflicting Findings:\n{conflicts_block}\n\n"
            f"Missing Local Information:\n{missing_block}"
        )

        config = types.GenerateContentConfig(
            system_instruction=ANSWER_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=_GeminiNarrativeSchema,
            temperature=0.1,
        )

        with workflow_span(
            "agriculture_research.gemini.generate",
            attributes={
                "workflow.stage": "gemini_call",
                "gen_ai.operation": "synthesize",
                "gen_ai.request.model": self._settings.gemini_model,
                "research.mode": "live",
            },
        ):
            response = await client.aio.models.generate_content(
                model=self._settings.gemini_model,
                contents=prompt,
                config=config,
            )
        parsed: _GeminiNarrativeSchema | None = None
        if hasattr(response, "parsed") and isinstance(response.parsed, _GeminiNarrativeSchema):
            parsed = response.parsed
        elif getattr(response, "text", None):
            parsed = _GeminiNarrativeSchema.model_validate_json(str(response.text))

        if parsed is None or not parsed.summary.strip():
            return None

        combined_check = " ".join([parsed.summary, *parsed.model_synthesis])
        _, has_prescription = classify_claim_category(combined_check)
        if has_prescription:
            return None

        cited_ids = set(re.findall(r"\bSRC\d+\b", combined_check))
        if not cited_ids.issubset(valid_ids):
            return None

        clean_synthesis = [s.strip() for s in parsed.model_synthesis if s.strip()]
        return parsed.summary.strip(), clean_synthesis


def build_evidence_table_rows(response: GroundedResearchResponse) -> list[dict[str, Any]]:
    """Build structured rows for CLI and Streamlit evidence & claim-verification tables."""
    src_map = {s.source_id: s for s in response.sources}
    rows: list[dict[str, Any]] = []

    for assessment in response.claim_assessments:
        all_sids = list(
            dict.fromkeys([*assessment.supporting_source_ids, *assessment.conflicting_source_ids])
        )
        publishers = [
            f"{sid}: {src_map[sid].publisher} ({SOURCE_TYPE_LABELS[src_map[sid].source_type]})"
            for sid in all_sids
            if sid in src_map
        ]
        rows.append(
            {
                "claim_id": assessment.claim_id,
                "status": assessment.status.value,
                "claim": assessment.claim_statement,
                "sources": ", ".join(all_sids) if all_sids else "None",
                "publishers": "; ".join(publishers) if publishers else "No verified source",
                "alignment": f"{assessment.alignment_score:.2f}",
                "crop_stage_relevance": assessment.crop_stage_relevance,
                "rationale": (
                    assessment.conflict_note
                    if assessment.status == VerificationStatus.CONFLICTING
                    and assessment.conflict_note
                    else (
                        assessment.missing_evidence_note
                        if assessment.status == VerificationStatus.UNKNOWN
                        and assessment.missing_evidence_note
                        else assessment.exact_support_rationale
                    )
                ),
            }
        )
    return rows


async def compose_grounded_response(
    *,
    request: CropResearchRequest,
    context: AgriculturalContext,
    research_questions: list[ResearchQuestion],
    search_queries: list[SearchQuery],
    executed_web_queries: list[str],
    sources: list[SourceRecord],
    evidence_items: list[EvidenceItem],
    claims: list[ResearchClaim],
    claim_assessments: list[ClaimAssessment],
    missing_information: list[MissingInformation],
    mode_used: Literal["demo", "live"],
    warnings: list[str],
    trace: WorkflowTrace,
    synthesis_backend: AnswerSynthesisBackend | None = None,
) -> GroundedResearchResponse:
    """Compose a complete, citation-preserving GroundedResearchResponse."""
    key_findings: list[GroundedFinding] = []
    conflicting_findings: list[str] = []
    unknown_or_unverified: list[str] = []

    for assessment in claim_assessments:
        if (
            assessment.status
            in {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED}
            and assessment.allow_as_established_finding
            and assessment.supporting_source_ids
        ):
            cite_str = format_inline_citations(assessment.supporting_source_ids)
            statement = assessment.claim_statement.rstrip(".")
            finding_line = f"{statement} {cite_str}."
            caveat = (
                assessment.exact_support_rationale
                if assessment.status == VerificationStatus.PARTIALLY_SUPPORTED
                else None
            )
            key_findings.append(
                GroundedFinding(
                    claim_id=assessment.claim_id,
                    finding_text=finding_line,
                    status=assessment.status,
                    source_ids=list(assessment.supporting_source_ids),
                    caveat=caveat,
                )
            )
        elif assessment.status == VerificationStatus.CONFLICTING:
            sup_cite = format_inline_citations(assessment.supporting_source_ids)
            conf_cite = format_inline_citations(assessment.conflicting_source_ids)
            detail = assessment.conflict_note or assessment.exact_support_rationale
            conflicting_findings.append(
                f"{assessment.claim_statement} — Supporting evidence {sup_cite or '[none]'} vs "
                f"conflicting/qualifying evidence {conf_cite or '[none]'}: {detail}"
            )
        else:
            reason = assessment.missing_evidence_note or assessment.exact_support_rationale
            unknown_or_unverified.append(
                f"[{assessment.status.value}] {assessment.claim_statement} ({reason})"
            )

    summary, model_synthesis = _build_deterministic_narrative(
        context=context,
        findings=key_findings,
        conflicts=conflicting_findings,
        unknowns=unknown_or_unverified,
        missing=missing_information,
        sources=sources,
    )

    if synthesis_backend is not None and sources and (key_findings or conflicting_findings):
        try:
            llm_result = await synthesis_backend.synthesize_narrative(
                request=request,
                context=context,
                findings=key_findings,
                conflicts=conflicting_findings,
                missing=missing_information,
                sources=sources,
            )
            if llm_result is not None:
                summary, model_synthesis = llm_result
        except Exception as exc:
            warnings = [*warnings, f"Fell back to deterministic answer synthesis: {exc}"]

    next_questions = _build_next_questions(context, missing_information, conflicting_findings)
    consultation_matters = _build_professional_consultation_matters(context)
    limitations = _build_limitations(mode_used, sources, missing_information, warnings)

    return GroundedResearchResponse(
        request=request,
        context=context,
        research_questions=research_questions,
        search_queries=search_queries,
        executed_web_queries=executed_web_queries,
        sources=sources,
        evidence_items=evidence_items,
        claims=claims,
        claim_assessments=claim_assessments,
        summary=summary,
        key_findings=key_findings,
        model_synthesis=model_synthesis,
        conflicting_findings=conflicting_findings,
        unknown_or_unverified=unknown_or_unverified,
        missing_information=missing_information,
        next_questions=next_questions,
        professional_consultation_matters=consultation_matters,
        limitations=limitations,
        responsible_use_notice=RESPONSIBLE_USE_NOTICE,
        mode_used=mode_used,
        warnings=warnings,
        trace=trace,
    )


def _build_deterministic_narrative(
    *,
    context: AgriculturalContext,
    findings: list[GroundedFinding],
    conflicts: list[str],
    unknowns: list[str],
    missing: list[MissingInformation],
    sources: list[SourceRecord],
) -> tuple[str, list[str]]:
    crop_label = context.crop or "the target crop"
    soil_label = f" in {context.soil_type} soil" if context.soil_type else ""
    cond_label = f" experiencing {context.observed_condition}" if context.observed_condition else ""

    if not sources or not findings:
        summary = (
            "Insufficient verified agricultural evidence was retrieved to establish "
            f"source-supported management findings for {crop_label}{soil_label}{cond_label}. "
            "No unsupported irrigation schedules, fertilizer rates, or chemical treatments "
            f"are generated; review the {len(missing)} missing local field variables and "
            "consult local Cooperative Extension."
        )
        synthesis = [
            "Model synthesis notice: Because verified source evidence is absent or insufficient, "
            "all operational claims remain classified as UNKNOWN until authoritative USDA, FAO, or "
            "Cooperative Extension sources and site-specific field diagnostics are gathered."
        ]
        return summary, synthesis

    top_sids = list(dict.fromkeys(sid for f in findings for sid in f.source_ids))[:4]
    cite_tag = format_inline_citations(top_sids)
    supported_cnt = sum(1 for f in findings if f.status == VerificationStatus.SUPPORTED)
    partial_cnt = sum(1 for f in findings if f.status == VerificationStatus.PARTIALLY_SUPPORTED)

    conflict_clause = (
        f" Retrieved studies also highlight {len(conflicts)} area(s) of trade-off or "
        "conflicting results depending on market class, cultivar, and growth stage."
        if conflicts
        else ""
    )
    missing_names = ", ".join(m.field_name.replace("_", " ") for m in missing[:3])

    summary = (
        f"Across {len(sources)} normalized agricultural source(s) {cite_tag}, current "
        f"research yields {supported_cnt} supported and {partial_cnt} partially supported "
        f"finding(s) for {crop_label}{soil_label}{cond_label}.{conflict_clause} "
        f"Before translating literature benchmarks to a specific field, local verification of "
        f"{missing_names or 'site conditions'} is essential."
    )

    synthesis = [
        (
            f"Synthesis across soil physics & plant physiology: Combining {crop_label} "
            f"water-stress research with {context.soil_type or 'site'} hydraulic behavior "
            "indicates that matching "
            "application rates to soil infiltration capacity and monitoring root-zone "
            "matric potential "
            "mitigates both drought-induced blossom/fruit disorders and "
            "saturation-induced root hypoxia."
        ),
        (
            "Synthesis on transferability: Published deficit-irrigation thresholds are "
            "typically derived "
            "under controlled cultivar, salinity, and evapotranspiration regimes; "
            "site-specific sensor "
            "feedback rather than fixed calendar intervals governs safe field adaptation."
        ),
    ]
    if unknowns:
        synthesis.append(
            f"Epistemic boundary: {len(unknowns)} candidate claim(s) lacked sufficient "
            "direct support or crossed prescription safety boundaries and were excluded "
            "from established findings."
        )
    return summary, synthesis


def _build_next_questions(
    context: AgriculturalContext,
    missing: list[MissingInformation],
    conflicts: list[str],
) -> list[str]:
    crop_label = context.crop or "crop"
    questions: list[str] = [
        (
            f"What is the current phenological stage of the {crop_label} stand "
            "(flowering/fruit set vs "
            "late fruit sizing/ripening), and are blossom-end rot or fruit cracking "
            "symptoms already visible?"
        ),
        (
            "What do root-zone soil moisture sensors (tensiometers or volumetric probes "
            "at 15 cm and "
            "30–45 cm) and physical soil-core checks show regarding active root depth "
            "and subsurface compaction?"
        ),
        (
            "What is the irrigation system's actual application rate (mm/hr) relative "
            "to the clay soil's "
            "basic infiltration rate, and can irrigation events be pulsed "
            "(cycle-and-soak) to prevent ponding?"
        ),
        (
            "What are the local 7-day reference evapotranspiration (ETo) values and "
            "irrigation water "
            "salinity (ECw) levels from the nearest agricultural weather station and water test?"
        ),
    ]
    if conflicts:
        questions.append(
            "Is the production goal maximizing total fresh-market yield/size or processing soluble "
            "solids (Brix), given documented trade-offs under deficit irrigation?"
        )
    if missing and len(questions) < 5:
        questions.append(
            f"How can {missing[0].description.lower()} be measured before adjusting management?"
        )
    return questions[:5]


def _build_professional_consultation_matters(context: AgriculturalContext) -> list[str]:
    crop_label = context.crop or "crop"
    return [
        (
            f"Site-specific irrigation scheduling and sensor threshold calibration for "
            f"{crop_label} "
            "with a local Cooperative Extension irrigation/vegetable specialist or "
            "Certified Crop Adviser (CCA)."
        ),
        (
            "Diagnosis of wilting Causes: distinguishing physical drought stress from "
            "root/vascular "
            "pathogens (e.g., Phytophthora, Verticillium, Fusarium, or root-knot "
            "nematodes) aggravated "
            "by wet-dry cycles in heavy clay via an accredited plant diagnostic clinic."
        ),
        (
            "Fertigation, calcium nutrition, salinity leaching fractions, or any "
            "crop-protection product "
            "decisions, which must follow laboratory soil/tissue tests, local water "
            "quality regulations, "
            "and legally binding product labels."
        ),
    ]


def _build_limitations(
    mode_used: Literal["demo", "live"],
    sources: list[SourceRecord],
    missing: list[MissingInformation],
    warnings: list[str],
) -> list[str]:
    lims: list[str] = []
    if mode_used == "demo":
        lims.append(
            "Executed in deterministic offline Demo Mode using curated fixture metadata from "
            "USDA-ARS, FAO, Land-Grant Cooperative Extension, NOAA/NIDIS, and "
            "peer-reviewed agronomy "
            "literature; configure GEMINI_API_KEY and Live Mode for real-time Google "
            "Search grounding."
        )
    else:
        lims.append(
            "Live Google Search grounding captures publicly indexed summaries and "
            "snippets available at "
            "retrieval time and may not include paywalled full-text tables or local "
            "county bulletins."
        )
    lims.append(
        f"{len(missing)} site-specific agronomic variable(s) (such as soil hydraulic curves, "
        "local ETo, cultivar genetics, and system uniformity) were not measured in this session."
    )
    lims.append(
        "Deterministic claim verification checks source authority, lexical/topic "
        "alignment, recency, "
        "and contradiction signals, but cannot substitute for peer agronomist review of "
        "primary experimental data."
    )
    if not sources:
        lims.append("Zero verifiable external sources were available for this run.")
    if warnings:
        lims.append(f"Workflow recorded {len(warnings)} operational warning(s) during execution.")
    return lims
