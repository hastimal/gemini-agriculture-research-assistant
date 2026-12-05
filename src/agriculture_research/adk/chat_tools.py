"""Typed, run-scoped Google ADK inspection tools for the conversational Research Agent.

Every tool operates strictly on a completed `GroundedResearchResponse`, emits an OpenTelemetry
child span + bounded tool counter, and never executes external web searches.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from google.adk.tools.function_tool import FunctionTool

from agriculture_research.config import get_settings
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    GroundedResearchResponse,
    VerificationStatus,
    compute_run_kpis,
)
from agriculture_research.telemetry import get_metrics_recorder, workflow_span

CHAT_TOOL_NAMES: tuple[str, ...] = (
    "get_run_summary",
    "list_research_questions",
    "list_search_queries",
    "search_run_sources",
    "get_source_details",
    "search_evidence",
    "list_claims_by_status",
    "explain_claim_assessment",
    "list_conflicting_findings",
    "list_missing_information",
    "get_citations_for_claim",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "why",
        "how",
        "are",
        "was",
        "were",
        "which",
        "about",
        "into",
        "does",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "would",
        "should",
        "say",
        "says",
        "research",
        "run",
        "source",
        "sources",
        "evidence",
        "claim",
        "claims",
        "tell",
        "show",
        "explain",
        "give",
    }
)


def _tokenize_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


class RunScopedToolset:
    """Suite of 11 typed tools bound to a specific `GroundedResearchResponse`."""

    def __init__(
        self,
        response: GroundedResearchResponse,
        *,
        mode: str | None = None,
        surface: str | None = None,
    ) -> None:
        self._response = response
        self._mode = mode or response.mode_used
        self._surface = surface or get_settings().agri_execution_surface
        self._invoked_tools: list[str] = []

    @property
    def response(self) -> GroundedResearchResponse:
        return self._response

    @property
    def invoked_tools(self) -> list[str]:
        return list(self._invoked_tools)

    def clear_invocations(self) -> None:
        self._invoked_tools.clear()

    def _run_instrumented(
        self,
        tool_name: str,
        fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        rec = get_metrics_recorder()
        self._invoked_tools.append(tool_name)
        try:
            with workflow_span(
                "agriculture_research.adk.tool",
                run_id=self._response.trace.run_id,
                attributes={
                    "workflow.stage": "adk_tool",
                    "adk.tool_name": tool_name,
                    "research.mode": self._mode,
                    "chat.linked_run_id": self._response.trace.run_id,
                    "chat.linked_trace_id": self._response.trace.trace_id or "",
                },
            ):
                result = fn()
            rec.record_agent_tool_call(
                tool_name=tool_name,
                mode=self._mode,
                status="ok",
                surface=self._surface,
            )
            return result
        except Exception:
            rec.record_agent_tool_call(
                tool_name=tool_name,
                mode=self._mode,
                status="error",
                surface=self._surface,
            )
            raise

    def get_run_summary(self) -> dict[str, Any]:
        """Return run metadata, extracted context, KPI counts, executive summary, and findings."""

        def _impl() -> dict[str, Any]:
            r = self._response
            kpis = compute_run_kpis(r)
            return {
                "run_id": r.trace.run_id,
                "trace_id": r.trace.trace_id,
                "mode_used": r.mode_used,
                "model_used": r.model_used,
                "question": r.request.question,
                "context": {
                    "crop": r.context.crop,
                    "location": r.context.location,
                    "soil_type": r.context.soil_type,
                    "growth_stage": r.context.growth_stage,
                    "climate": r.context.climate,
                    "management_objective": r.context.management_objective,
                    "observed_condition": r.context.observed_condition,
                },
                "kpis": kpis.model_dump(),
                "summary": r.summary,
                "key_findings": [f.model_dump() for f in r.key_findings],
                "model_synthesis": list(r.model_synthesis),
                "next_questions": list(r.next_questions),
                "limitations": list(r.limitations),
            }

        return self._run_instrumented("get_run_summary", _impl)

    def list_research_questions(self) -> dict[str, Any]:
        """List all decomposed research sub-questions and priorities from the run."""

        def _impl() -> dict[str, Any]:
            return {
                "count": len(self._response.research_questions),
                "research_questions": [rq.model_dump() for rq in self._response.research_questions],
            }

        return self._run_instrumented("list_research_questions", _impl)

    def list_search_queries(self, question_id: str = "") -> dict[str, Any]:
        """List generated search queries and their fan-out execution telemetry."""

        def _impl() -> dict[str, Any]:
            qid_filter = question_id.strip().upper()
            if self._response.query_executions:
                items = [
                    qe.model_dump()
                    for qe in self._response.query_executions
                    if not qid_filter or qe.question_id.upper() == qid_filter
                ]
            else:
                items = [
                    sq.model_dump()
                    for sq in self._response.search_queries
                    if not qid_filter or sq.question_id.upper() == qid_filter
                ]
            return {
                "count": len(items),
                "queries": items,
                "executed_web_queries": list(self._response.executed_web_queries),
            }

        return self._run_instrumented("list_search_queries", _impl)

    def search_run_sources(
        self,
        keyword: str = "",
        source_type: str = "",
        max_authority_tier: int = 8,
    ) -> dict[str, Any]:
        """Search and rank normalized sources in this run by keyword, source type, or authority."""

        def _impl() -> dict[str, Any]:
            tokens = _tokenize_keywords(keyword)
            st_filter = source_type.strip().lower()
            matched: list[tuple[int, dict[str, Any]]] = []

            for src in self._response.sources:
                if src.authority_tier > max_authority_tier:
                    continue
                if st_filter and st_filter not in src.source_type.value.lower():
                    continue
                haystack = " ".join(
                    [
                        src.source_id,
                        src.title,
                        src.publisher,
                        src.geographic_scope,
                        " ".join(src.crop_applicability),
                        " ".join(src.supporting_snippets),
                    ]
                ).lower()
                if tokens:
                    hits = sum(1 for tok in tokens if tok in haystack)
                    if hits == 0:
                        continue
                else:
                    hits = 1
                matched.append(
                    (
                        hits * 10 - src.authority_tier,
                        {
                            "source_id": src.source_id,
                            "title": src.title,
                            "publisher": src.publisher,
                            "source_type": src.source_type.value,
                            "source_type_label": SOURCE_TYPE_LABELS[src.source_type],
                            "authority_tier": src.authority_tier,
                            "publication_date": src.publication_date,
                            "geographic_scope": src.geographic_scope,
                            "crop_applicability": list(src.crop_applicability),
                            "canonical_url": src.canonical_url,
                            "snippet_preview": (
                                src.supporting_snippets[0] if src.supporting_snippets else ""
                            ),
                        },
                    )
                )

            matched.sort(key=lambda pair: pair[0], reverse=True)
            results = [item for _, item in matched]
            return {
                "found": bool(results),
                "count": len(results),
                "sources": results,
            }

        return self._run_instrumented("search_run_sources", _impl)

    def get_source_details(self, source_id: str) -> dict[str, Any]:
        """Return full metadata, snippets, and linked evidence items for a specific source ID."""

        def _impl() -> dict[str, Any]:
            sid = source_id.strip().upper()
            src = next(
                (s for s in self._response.sources if s.source_id.upper() == sid),
                None,
            )
            if src is None:
                return {
                    "found": False,
                    "source_id": sid,
                    "message": f"Source '{sid}' was not found in this research run.",
                }
            ev_items = [
                ev.model_dump()
                for ev in self._response.evidence_items
                if ev.source_id.upper() == sid
            ]
            return {
                "found": True,
                "source": {
                    **src.model_dump(),
                    "source_type_label": SOURCE_TYPE_LABELS[src.source_type],
                },
                "evidence_items": ev_items,
            }

        return self._run_instrumented("get_source_details", _impl)

    def search_evidence(
        self,
        keyword: str = "",
        question_id: str = "",
    ) -> dict[str, Any]:
        """Search retrieved evidence facts and direct snippets (separated from synthesis)."""

        def _impl() -> dict[str, Any]:
            tokens = _tokenize_keywords(keyword)
            qid = question_id.strip().upper()
            src_by_id = {s.source_id: s for s in self._response.sources}
            scored: list[tuple[int, dict[str, Any]]] = []

            for ev in self._response.evidence_items:
                if qid and qid not in [q.upper() for q in ev.question_ids]:
                    continue
                src = src_by_id.get(ev.source_id)
                haystack = " ".join(
                    [
                        ev.extracted_fact,
                        ev.direct_snippet or "",
                        " ".join(ev.topic_tags),
                        ev.geographic_relevance,
                        ev.crop_stage_relevance,
                        src.title if src else "",
                        src.publisher if src else "",
                    ]
                ).lower()
                if tokens:
                    hits = sum(1 for tok in tokens if tok in haystack)
                    if hits == 0:
                        continue
                else:
                    hits = 1
                tier_bonus = (9 - src.authority_tier) if src else 0
                scored.append(
                    (
                        hits * 10 + tier_bonus,
                        {
                            "evidence_id": ev.evidence_id,
                            "source_id": ev.source_id,
                            "source_title": src.title if src else "",
                            "publisher": src.publisher if src else "",
                            "authority_tier": src.authority_tier if src else 8,
                            "question_ids": list(ev.question_ids),
                            "extracted_fact": ev.extracted_fact,
                            "direct_snippet": ev.direct_snippet,
                            "model_interpretation": ev.model_interpretation,
                            "stance": ev.stance,
                            "topic_tags": list(ev.topic_tags),
                            "geographic_relevance": ev.geographic_relevance,
                            "crop_stage_relevance": ev.crop_stage_relevance,
                        },
                    )
                )

            scored.sort(key=lambda pair: pair[0], reverse=True)
            items = [item for _, item in scored]
            return {
                "found": bool(items),
                "count": len(items),
                "evidence": items,
            }

        return self._run_instrumented("search_evidence", _impl)

    def list_claims_by_status(self, status: str = "") -> dict[str, Any]:
        """List evaluated claims filtered by verification status or `SUPPRESSED`."""

        def _impl() -> dict[str, Any]:
            norm = status.strip().upper()
            assessments = self._response.claim_assessments
            if norm == "SUPPRESSED":
                filtered = [
                    a
                    for a in assessments
                    if a.is_safety_suppressed
                    or (
                        not a.allow_as_established_finding
                        and a.status != VerificationStatus.CONFLICTING
                    )
                ]
            elif norm in {
                "SUPPORTED",
                "PARTIALLY_SUPPORTED",
                "CONFLICTING",
                "UNKNOWN",
            }:
                filtered = [a for a in assessments if a.status.value == norm]
            else:
                filtered = list(assessments)

            return {
                "count": len(filtered),
                "status_filter": norm or "ALL",
                "claims": [
                    {
                        "claim_id": a.claim_id,
                        "claim_statement": a.claim_statement,
                        "status": a.status.value,
                        "supporting_source_ids": list(a.supporting_source_ids),
                        "conflicting_source_ids": list(a.conflicting_source_ids),
                        "alignment_score": a.alignment_score,
                        "authority_tier_best": a.authority_tier_best,
                        "is_safety_suppressed": a.is_safety_suppressed,
                        "suppression_reason": a.suppression_reason,
                        "allow_as_established_finding": a.allow_as_established_finding,
                        "exact_support_rationale": a.exact_support_rationale,
                    }
                    for a in filtered
                ],
            }

        return self._run_instrumented("list_claims_by_status", _impl)

    def explain_claim_assessment(self, claim_id_or_keyword: str) -> dict[str, Any]:
        """Return detailed deterministic verification rationale for a claim ID or keyword."""

        def _impl() -> dict[str, Any]:
            needle = claim_id_or_keyword.strip()
            upper = needle.upper()
            exact = next(
                (a for a in self._response.claim_assessments if a.claim_id.upper() == upper),
                None,
            )
            if exact is not None:
                matches = [exact]
            else:
                tokens = _tokenize_keywords(needle)
                matches = [
                    a
                    for a in self._response.claim_assessments
                    if (tokens and any(tok in a.claim_statement.lower() for tok in tokens))
                    or (not tokens and needle.lower() in a.claim_statement.lower())
                ]
            if not matches:
                return {
                    "found": False,
                    "query": needle,
                    "message": "No matching claim assessment was found in this research run.",
                }
            return {
                "found": True,
                "count": len(matches),
                "assessments": [m.model_dump() for m in matches[:5]],
            }

        return self._run_instrumented("explain_claim_assessment", _impl)

    def list_conflicting_findings(self) -> dict[str, Any]:
        """List conflicting or trade-off findings and their opposing source citations."""

        def _impl() -> dict[str, Any]:
            conflicting_assessments = [
                a.model_dump()
                for a in self._response.claim_assessments
                if a.status == VerificationStatus.CONFLICTING
            ]
            return {
                "count": len(self._response.conflicting_findings),
                "conflicting_findings": list(self._response.conflicting_findings),
                "conflicting_assessments": conflicting_assessments,
            }

        return self._run_instrumented("list_conflicting_findings", _impl)

    def list_missing_information(self) -> dict[str, Any]:
        """List missing local field measurements and professional consultation items."""

        def _impl() -> dict[str, Any]:
            return {
                "count": len(self._response.missing_information),
                "missing_information": [m.model_dump() for m in self._response.missing_information],
                "professional_consultation_matters": list(
                    self._response.professional_consultation_matters
                ),
                "next_questions": list(self._response.next_questions),
            }

        return self._run_instrumented("list_missing_information", _impl)

    def get_citations_for_claim(self, claim_id: str) -> dict[str, Any]:
        """Return full source records and snippets cited for a specific claim ID."""

        def _impl() -> dict[str, Any]:
            cid = claim_id.strip().upper()
            assessment = next(
                (a for a in self._response.claim_assessments if a.claim_id.upper() == cid),
                None,
            )
            if assessment is None:
                return {
                    "found": False,
                    "claim_id": cid,
                    "message": f"Claim '{cid}' was not found in this research run.",
                }
            src_map = {s.source_id: s for s in self._response.sources}
            ev_map = {e.evidence_id: e for e in self._response.evidence_items}
            supporting_sources = [
                {
                    "source_id": sid,
                    "title": src_map[sid].title,
                    "publisher": src_map[sid].publisher,
                    "authority_tier": src_map[sid].authority_tier,
                    "canonical_url": src_map[sid].canonical_url,
                }
                for sid in assessment.supporting_source_ids
                if sid in src_map
            ]
            conflicting_sources = [
                {
                    "source_id": sid,
                    "title": src_map[sid].title,
                    "publisher": src_map[sid].publisher,
                    "authority_tier": src_map[sid].authority_tier,
                    "canonical_url": src_map[sid].canonical_url,
                }
                for sid in assessment.conflicting_source_ids
                if sid in src_map
            ]
            supporting_evidence = [
                ev_map[eid].model_dump()
                for eid in assessment.supporting_evidence_ids
                if eid in ev_map
            ]
            return {
                "found": True,
                "claim_id": assessment.claim_id,
                "claim_statement": assessment.claim_statement,
                "status": assessment.status.value,
                "supporting_sources": supporting_sources,
                "conflicting_sources": conflicting_sources,
                "supporting_evidence": supporting_evidence,
            }

        return self._run_instrumented("get_citations_for_claim", _impl)

    def as_adk_function_tools(self) -> list[FunctionTool]:
        """Wrap all 11 run-scoped tools as Google ADK `FunctionTool` instances."""
        return [
            FunctionTool(func=self.get_run_summary),
            FunctionTool(func=self.list_research_questions),
            FunctionTool(func=self.list_search_queries),
            FunctionTool(func=self.search_run_sources),
            FunctionTool(func=self.get_source_details),
            FunctionTool(func=self.search_evidence),
            FunctionTool(func=self.list_claims_by_status),
            FunctionTool(func=self.explain_claim_assessment),
            FunctionTool(func=self.list_conflicting_findings),
            FunctionTool(func=self.list_missing_information),
            FunctionTool(func=self.get_citations_for_claim),
        ]
