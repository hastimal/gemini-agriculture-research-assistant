"""Installed CLI entrypoint (`crop-research`) for Gemini Agriculture Research Assistant."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Literal

from agriculture_research import __version__
from agriculture_research.adk import CropResearchAgent
from agriculture_research.config import ConfigurationError, get_settings, redact_secrets
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    CropResearchRequest,
    GroundedResearchResponse,
)


def _format_report(response: GroundedResearchResponse) -> str:
    """Format a concise, provenance-preserving CLI report."""
    lines: list[str] = [
        "=" * 80,
        "GEMINI AGRICULTURE RESEARCH ASSISTANT — EVIDENCE-GROUNDED REPORT",
        (
            f"Mode: {response.mode_used.upper()} | Run ID: {response.trace.run_id} | "
            f"Duration: {response.trace.total_duration_ms:.1f} ms"
        ),
        "=" * 80,
        f"Question: {response.request.question}",
        "",
        "Summary:",
        response.summary,
        "",
        f"Claim Assessments ({len(response.claim_assessments)}):",
    ]
    for assessment in response.claim_assessments:
        lines.append(f"  - [{assessment.status.value.upper()}] {assessment.claim_statement}")
        lines.append(f"    Reason: {assessment.exact_support_rationale}")
    lines.append("")
    lines.append(f"Sources ({len(response.sources)}):")
    for idx, src in enumerate(response.sources, start=1):
        label = SOURCE_TYPE_LABELS.get(src.source_type, src.source_type.value)
        lines.append(f"  [{idx}] {src.title} ({label}) — {src.canonical_url}")
    return "\n".join(lines)


def _emit_output(
    response: GroundedResearchResponse,
    *,
    output_json: bool,
    output_path: str | None,
) -> None:
    """Print or write the research response."""
    payload = (
        json.dumps(response.model_dump(mode="json"), indent=2)
        if output_json
        else _format_report(response)
    )
    if output_path:
        Path(output_path).write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote output to {output_path}")
    else:
        print(payload)


def _run_research_sync(
    *,
    question: str,
    mode: Literal["auto", "demo", "live"],
    crop: str = "",
    location: str = "",
    soil: str = "",
    growth_stage: str = "",
    output_json: bool = False,
    output_path: str | None = None,
) -> int:
    """Execute a research workflow synchronously."""
    settings = get_settings().model_copy(update={"agri_execution_surface": "cli"})
    overrides = AgriculturalContext(
        crop=crop.strip() or None,
        location=location.strip() or None,
        soil_type=soil.strip() or None,
        growth_stage=growth_stage.strip() or None,
    )
    has_overrides = any(
        [overrides.crop, overrides.location, overrides.soil_type, overrides.growth_stage]
    )
    request = CropResearchRequest(
        question=question,
        mode=mode,
        context_overrides=overrides if has_overrides else None,
        max_questions=settings.agri_max_research_questions,
    )
    agent = CropResearchAgent(settings=settings)
    try:
        response = asyncio.run(agent.research(request))
    except ConfigurationError as exc:
        print(f"Configuration error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        print(f"Execution failed: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    _emit_output(response, output_json=output_json, output_path=output_path)
    return 0


def _cmd_version() -> int:
    """Print the installed package version."""
    print(__version__)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run the deterministic offline tomato-irrigation demonstration."""
    return _run_research_sync(
        question=PRIMARY_DEMO_QUESTION,
        mode="demo",
        output_json=args.output_json,
        output_path=args.output,
    )


def _cmd_research(args: argparse.Namespace) -> int:
    """Run a crop research question in demo, live, or auto mode."""
    return _run_research_sync(
        question=args.question,
        mode=args.mode,
        crop=args.crop,
        location=args.location,
        soil=args.soil,
        growth_stage=args.growth_stage,
        output_json=args.output_json,
        output_path=args.output,
    )


def _cmd_ui(args: argparse.Namespace) -> int:
    """Launch the Streamlit UI from the installed package."""
    if importlib.util.find_spec("streamlit") is None:
        print(
            "Streamlit is not installed. Install UI extras with:\n"
            "  pip install 'gemini-agriculture-research-assistant[ui]'",
            file=sys.stderr,
        )
        return 2

    app_path = Path(__file__).resolve().parent / "app.py"
    print(
        f"Starting Crop Research Assistant UI at http://{args.host}:{args.port}\n"
        "Note: Docker observability services (Grafana, Tempo, Prometheus, OTel Collector) "
        "are not started automatically by a pip installation."
    )
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
        "--server.headless",
        "true",
    ]
    return subprocess.call(cmd)


def _cmd_doctor() -> int:
    """Inspect environment, dependencies, and configuration without printing secrets."""
    settings = get_settings()
    ui_installed = importlib.util.find_spec("streamlit") is not None
    adk_installed = importlib.util.find_spec("google.adk") is not None
    otel_installed = importlib.util.find_spec("opentelemetry") is not None
    key_present = bool(
        settings.gemini_api_key and settings.gemini_api_key.get_secret_value().strip()
    )

    lines = [
        f"Package version : {__version__}",
        f"Python version  : {platform.python_version()}",
        f"Gemini API key  : {'configured' if key_present else 'not set (demo mode ready)'}",
        f"Primary model   : {settings.gemini_model}",
        f"Fallback model  : {settings.gemini_fallback_model}",
        f"Live mode ready : {'yes' if key_present else 'no (demo mode ready)'}",
        f"UI extra        : {'installed' if ui_installed else 'not installed ([ui])'}",
        f"ADK extra       : {'installed' if adk_installed else 'not installed ([adk])'}",
        f"OTel extra      : {'installed' if otel_installed else 'not installed ([observability])'}",
        f"OTLP endpoint   : {settings.otel_exporter_otlp_endpoint or 'not configured'}",
    ]
    print("\n".join(lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for `crop-research`."""
    parser = argparse.ArgumentParser(
        prog="crop-research",
        description="Evidence-grounded crop research assistant powered by Gemini & Google ADK.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("version", help="Print the installed package version.")

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run the deterministic offline tomato-irrigation demonstration (no API key required).",
    )
    demo_parser.add_argument("--json", action="store_true", dest="output_json", help="Emit JSON.")
    demo_parser.add_argument("--output", "-o", default=None, help="Write output to a file.")

    research_parser = subparsers.add_parser(
        "research",
        help="Run a crop research question.",
    )
    research_parser.add_argument("question", help="Agricultural research question to investigate.")
    research_parser.add_argument(
        "--mode",
        choices=("auto", "demo", "live"),
        default="auto",
        help="Execution mode (default: auto).",
    )
    research_parser.add_argument("--crop", default="", help="Optional crop name.")
    research_parser.add_argument("--location", default="", help="Optional location.")
    research_parser.add_argument("--soil", default="", help="Optional soil type.")
    research_parser.add_argument("--growth-stage", default="", help="Optional growth stage.")
    research_parser.add_argument(
        "--json", action="store_true", dest="output_json", help="Emit JSON."
    )
    research_parser.add_argument("--output", "-o", default=None, help="Write output to a file.")

    ui_parser = subparsers.add_parser("ui", help="Launch the Streamlit web interface.")
    ui_parser.add_argument("--host", default="localhost", help="Bind host (default: localhost).")
    ui_parser.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501).")

    subparsers.add_parser(
        "doctor",
        help="Check Python, package, optional extras, and Gemini configuration.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the `crop-research` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        return _cmd_version()
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "research":
        return _cmd_research(args)
    if args.command == "ui":
        return _cmd_ui(args)
    if args.command == "doctor":
        return _cmd_doctor()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
