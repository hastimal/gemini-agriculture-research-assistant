#!/usr/bin/env python3
"""CLI demonstration for the Gemini Agriculture Research Assistant."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Literal

# Ensure local src/ layout works even when invoked directly without package install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agriculture_research.adk import CropResearchAgent  # noqa: E402
from agriculture_research.config import (  # noqa: E402
    ConfigurationError,
    get_settings,
    redact_secrets,
)
from agriculture_research.demo import PRIMARY_DEMO_QUESTION  # noqa: E402
from agriculture_research.models import (  # noqa: E402
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    CropResearchRequest,
    GroundedResearchResponse,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for demo and live crop research runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Run an evidence-grounded crop research workflow using deterministic demo fixtures "
            "or live Gemini + Google Search grounding."
        )
    )
    parser.add_argument(
        "--question",
        default=PRIMARY_DEMO_QUESTION,
        help="Agricultural research question to investigate (defaults to tomato clay "
        "drought demo).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "demo", "live"),
        default="auto",
        help="Execution mode: 'demo' (offline fixtures), 'live' (requires "
        "GEMINI_API_KEY), or 'auto'.",
    )
    parser.add_argument("--crop", default="", help="Optional crop override (e.g., tomato).")
    parser.add_argument("--location", default="", help="Optional location override.")
    parser.add_argument("--soil-type", default="", help="Optional soil type override.")
    parser.add_argument("--growth-stage", default="", help="Optional growth stage override.")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit full GroundedResearchResponse as formatted JSON.",
    )
    return parser


def format_cli_report(response: GroundedResearchResponse) -> str:
    """Format a human-readable, provenance-preserving CLI report."""
    lines: list[str] = []
    sep = "=" * 88
    subsep = "-" * 88

    lines.append(sep)
    lines.append("GEMINI AGRICULTURE RESEARCH ASSISTANT — EVIDENCE-GROUNDED REPORT")
    lines.append(
        f"Mode: {response.mode_used.upper()} | Run ID: {response.trace.run_id} | "
        f"Duration: {response.trace.total_duration_ms:.1f} ms"
    )
    lines.append(sep)
    lines.append(f"\nQUESTION:\n  {response.request.question}\n")

    lines.append(subsep)
    lines.append("1. EXTRACTED AGRICULTURAL CONTEXT")
    lines.append(subsep)
    lines.append("  Provided Facts (User-Stated):")
    for fact in response.context.provided_facts or ["(None explicitly stated)"]:
        lines.append(f"    • {fact}")
    lines.append("  Inferred Context (Domain Framing — Unconfirmed Locally):")
    for inf in response.context.inferred_context or ["(None inferred)"]:
        lines.append(f"    • {inf}")

    lines.append(f"\n{subsep}")
    lines.append("2. DECOMPOSED RESEARCH QUESTIONS & GENERATED QUERIES")
    lines.append(subsep)
    sq_map = {sq.question_id: sq for sq in response.search_queries}
    for rq in response.research_questions:
        lines.append(f"  [{rq.question_id}] ({rq.focus_area}) {rq.question}")
        if rq.question_id in sq_map:
            lines.append(
                f"        Query [{sq_map[rq.question_id].query_id}]: {sq_map[rq.question_id].query}"
            )

    lines.append(f"\n{subsep}")
    lines.append(f"3. TRUSTED AGRICULTURAL SOURCES CONSULTED ({len(response.sources)})")
    lines.append(subsep)
    for src in response.sources:
        dup_note = f" [merged {src.duplicate_count} hits]" if src.duplicate_count > 1 else ""
        lines.append(
            f"  [{src.source_id}] {src.title}{dup_note}\n"
            f"         Publisher: {src.publisher} | "
            f"{SOURCE_TYPE_LABELS[src.source_type]} (Tier {src.authority_tier})\n"
            f"         Date: {src.publication_date or 'Unspecified'} | URL: {src.canonical_url}"
        )

    lines.append(f"\n{subsep}")
    lines.append("4. DETERMINISTIC CLAIM VERIFICATION")
    lines.append(subsep)
    for ca in response.claim_assessments:
        cites = ", ".join([*ca.supporting_source_ids, *ca.conflicting_source_ids]) or "None"
        rationale = ca.conflict_note or ca.missing_evidence_note or ca.exact_support_rationale
        lines.append(
            f"  [{ca.claim_id}] Status: {ca.status.value} | "
            f"Alignment: {ca.alignment_score:.2f} | Sources: {cites}\n"
            f"         Claim: {ca.claim_statement}\n"
            f"         Rationale: {rationale}"
        )

    lines.append(f"\n{subsep}")
    lines.append("5. DIRECT RESEARCH SUMMARY & SOURCE-SUPPORTED FINDINGS")
    lines.append(subsep)
    lines.append(f"  {response.summary}\n")
    lines.append("  Key Source-Supported Findings:")
    for kf in response.key_findings:
        lines.append(f"    • [{kf.status.value}] {kf.finding_text}")
    lines.append("\n  Model-Generated Synthesis (Distinct from Direct Source Facts):")
    for syn in response.model_synthesis:
        lines.append(f"    • {syn}")

    if response.conflicting_findings:
        lines.append(f"\n{subsep}")
        lines.append("6. CONFLICTING EVIDENCE & AGRONOMIC TRADE-OFFS")
        lines.append(subsep)
        for cf in response.conflicting_findings:
            lines.append(f"  ⚠ {cf}")

    lines.append(f"\n{subsep}")
    lines.append("7. MISSING LOCAL INFORMATION BEFORE FIELD APPLICATION")
    lines.append(subsep)
    for mi in response.missing_information:
        lines.append(
            f"  • [{mi.importance.upper()}] {mi.field_name}: {mi.description}\n"
            f"      Why it matters: {mi.why_it_matters}\n"
            f"      How to collect: {mi.how_to_collect}"
        )

    lines.append(f"\n{subsep}")
    lines.append("8. NEXT QUESTIONS, PROFESSIONAL CONSULTATION & RESPONSIBLE USE")
    lines.append(subsep)
    lines.append("  Questions to Investigate Next:")
    for nq in response.next_questions:
        lines.append(f"    • {nq}")
    lines.append("\n  Consult a Qualified Local Agricultural Professional For:")
    for pm in response.professional_consultation_matters:
        lines.append(f"    • {pm}")
    lines.append(f"\n  {response.responsible_use_notice}")

    lines.append(f"\n{subsep}")
    lines.append("9. WORKFLOW EXECUTION TRACE")
    lines.append(subsep)
    for step in response.trace.steps:
        counts_str = ", ".join(f"{k}={v}" for k, v in step.counts.items())
        lines.append(
            f"  • {step.label:<44} [{step.status.value.upper():<9}] "
            f"{step.duration_ms:>6.2f} ms  ({counts_str})"
        )
    lines.append(sep)
    return "\n".join(lines)


async def _async_main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings().model_copy(update={"agri_execution_surface": "cli"})

    overrides = AgriculturalContext(
        crop=args.crop or None,
        location=args.location or None,
        soil_type=args.soil_type or None,
        growth_stage=args.growth_stage or None,
    )
    has_overrides = any(
        [
            overrides.crop,
            overrides.location,
            overrides.soil_type,
            overrides.growth_stage,
        ]
    )
    mode: Literal["auto", "demo", "live"] = args.mode

    try:
        request = CropResearchRequest(
            question=args.question,
            context_overrides=overrides if has_overrides else None,
            mode=mode,
            max_questions=settings.agri_max_research_questions,
        )
        agent = CropResearchAgent(settings=settings)
        response = await agent.research(request)
    except ConfigurationError as exc:
        print(f"Configuration Error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Workflow Execution Error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    if args.output_json:
        print(json.dumps(response.model_dump(), indent=2))
    else:
        print(format_cli_report(response))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    return asyncio.run(_async_main(argv))


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(override=False)
    raise SystemExit(main())
