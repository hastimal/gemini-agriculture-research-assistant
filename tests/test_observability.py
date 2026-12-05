"""Automated tests for OpenTelemetry metrics, safe attributes, configs, and scripts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from agriculture_research.adk import CropResearchAgent
from agriculture_research.config import ConfigurationError, Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import CropResearchRequest
from agriculture_research.telemetry import (
    ALLOWED_METRIC_LABEL_KEYS,
    get_active_otlp_endpoint,
    get_in_memory_metrics_data,
    normalize_otlp_http_base,
    reset_telemetry_for_tests,
    sanitize_metric_labels,
    sanitize_span_attributes,
)
from agriculture_research.workflow import ResearchWorkflow

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_18_METRICS: frozenset[str] = frozenset(
    {
        "agriculture_research_workflow_runs_total",
        "agriculture_research_workflow_success_total",
        "agriculture_research_workflow_failures_total",
        "agriculture_research_workflow_duration_seconds",
        "agriculture_research_stage_duration_seconds",
        "agriculture_research_stage_failures_total",
        "agriculture_research_questions_generated",
        "agriculture_research_queries_generated",
        "agriculture_research_sources_retrieved",
        "agriculture_research_sources_deduplicated",
        "agriculture_research_evidence_items",
        "agriculture_research_claims_total",
        "agriculture_research_claims_supported",
        "agriculture_research_claims_partially_supported",
        "agriculture_research_claims_conflicting",
        "agriculture_research_claims_unknown",
        "agriculture_research_unsupported_claims_suppressed",
        "agriculture_research_grounding_failures_total",
    }
)


def _extract_metrics_map(metrics_data: Any) -> dict[str, list[Any]]:
    collected: dict[str, list[Any]] = {}
    if metrics_data is None:
        return collected
    for rm in metrics_data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                collected[metric.name] = list(metric.data.data_points)
    return collected


def test_normalize_otlp_http_base_and_telemetry_reinit() -> None:
    assert normalize_otlp_http_base(None) is None
    assert normalize_otlp_http_base("  ") is None
    assert normalize_otlp_http_base("http://otel-collector:4318/") == "http://otel-collector:4318"
    assert (
        normalize_otlp_http_base("http://otel-collector:4318/v1/traces")
        == "http://otel-collector:4318"
    )
    assert (
        normalize_otlp_http_base("http://otel-collector:4318/v1/metrics")
        == "http://otel-collector:4318"
    )

    store = reset_telemetry_for_tests(
        Settings(
            OTEL_SERVICE_NAME="gemini-agriculture-research-assistant",
            OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:4318/v1/traces",
        )
    )
    assert store is not None
    assert get_active_otlp_endpoint() == "http://127.0.0.1:4318"

    # Reset back to offline mode so subsequent tests do not export over HTTP
    reset_telemetry_for_tests(Settings(OTEL_EXPORTER_OTLP_ENDPOINT=None))
    assert get_active_otlp_endpoint() is None


def test_span_attribute_allowlist_strips_prompts_urls_questions_and_keys() -> None:
    fake_key = "AIza" + "TestSecretValue0000000000"
    raw_attrs: dict[str, Any] = {
        "research.mode": "demo",
        "workflow.stage": "verification",
        "workflow.status": "completed",
        "research.question_count": 4,
        "research.query_count": 4,
        "research.source_count": 7,
        "research.evidence_count": 7,
        "research.claim_count": 7,
        "research.supported_claim_count": 4,
        "research.unknown_claim_count": 1,
        "error.type": "None",
        # Sensitive / high-cardinality items that MUST be stripped:
        "user_question": PRIMARY_DEMO_QUESTION,
        "raw_prompt": "Full system + user prompt",
        "answer_text": "Detailed agronomic prose...",
        "source_excerpt": "Direct quote from bulletin",
        "canonical_url": "https://ars.usda.gov/tomato",
        "research.mode_url": "https://evil.example/leak",
        "gemini_api_key": fake_key,
        "crop": "tomato",
        "location": "Yolo County, CA",
    }

    cleaned = sanitize_span_attributes(raw_attrs, extra_secrets=(fake_key,))
    assert cleaned["research.mode"] == "demo"
    assert cleaned["workflow.stage"] == "verification"
    assert cleaned["research.source_count"] == 7
    assert "user_question" not in cleaned
    assert "raw_prompt" not in cleaned
    assert "answer_text" not in cleaned
    assert "source_excerpt" not in cleaned
    assert "canonical_url" not in cleaned
    assert "research.mode_url" not in cleaned
    assert "gemini_api_key" not in cleaned
    assert "crop" not in cleaned
    assert "location" not in cleaned


def test_metric_labels_reject_high_cardinality_and_sensitive_fields() -> None:
    dirty_labels = {
        "research_mode": "demo",
        "workflow_stage": "retrieval",
        "workflow_status": "completed",
        "surface": "cli",
        "error_type": "TimeoutError",
        "crop": "tomato",
        "location": "Davis, CA",
        "user_question": PRIMARY_DEMO_QUESTION,
        "url": "https://fao.org/tomato",
        "prompt": "secret prompt",
        "exception_message": "Connection refused at host X",
    }
    safe = sanitize_metric_labels(dirty_labels)
    assert set(safe.keys()).issubset(ALLOWED_METRIC_LABEL_KEYS)
    assert safe == {
        "research_mode": "demo",
        "workflow_stage": "retrieval",
        "workflow_status": "completed",
        "surface": "cli",
        "error_type": "TimeoutError",
    }
    # URLs or spaces in error_type must also be rejected
    bad_err = sanitize_metric_labels(
        {"research_mode": "live", "error_type": "https://secret.url/leak"}
    )
    assert "error_type" not in bad_err


@pytest.mark.asyncio
async def test_demo_and_error_workflows_emit_all_18_metrics_and_nested_spans() -> None:
    settings = Settings(
        GEMINI_API_KEY=None,
        AGRI_RESEARCH_MODE="demo",
        AGRI_EXECUTION_SURFACE="cli",
        OTEL_EXPORTER_OTLP_ENDPOINT=None,
    )
    store = reset_telemetry_for_tests(settings)

    workflow = ResearchWorkflow(settings=settings)
    agent = CropResearchAgent(settings=settings, workflow=workflow)

    response = await agent.research(
        CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    )
    assert response.trace.trace_id is not None

    # Trigger a missing-credentials failure and a grounding failure metric so all 18 series appear
    with pytest.raises(ConfigurationError):
        await workflow.run(CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="live"))

    from agriculture_research.telemetry import get_metrics_recorder

    get_metrics_recorder().record_grounding_failure(
        mode="live",
        error_type="UpstreamTimeout",
        surface="cli",
    )
    # Also record a degraded stage so stage_failures_total has a data point
    get_metrics_recorder().record_stage_completion(
        mode="demo",
        stage="retrieval",
        status="degraded",
        duration_seconds=0.02,
        surface="cli",
    )

    metrics_map = _extract_metrics_map(get_in_memory_metrics_data())
    assert EXPECTED_18_METRICS.issubset(set(metrics_map.keys()))

    for metric_name in EXPECTED_18_METRICS:
        points = metrics_map[metric_name]
        assert len(points) >= 1, f"Expected data points for {metric_name}"
        for dp in points:
            attr_keys = set(dp.attributes.keys()) if dp.attributes else set()
            assert attr_keys.issubset(ALLOWED_METRIC_LABEL_KEYS)

    # Check nested spans recorded for the successful run
    spans = store.get_spans_for_run(response.trace.run_id)
    names = {s.name for s in spans}
    assert "agriculture_research.workflow" in names
    assert "agriculture_research.verification" in names
    wf_span = next(s for s in spans if s.name == "agriculture_research.workflow")
    assert wf_span.attributes["research.mode"] == "demo"
    assert wf_span.attributes["research.question_count"] == 4
    assert wf_span.attributes["research.source_count"] == 7
    assert wf_span.attributes["research.supported_claim_count"] == 4
    assert wf_span.attributes["research.unknown_claim_count"] == 1


def test_observability_configs_and_compose_structure_are_valid() -> None:
    compose_data = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    services = compose_data["services"]
    expected_services = {
        "agriculture-research-app",
        "adk-dev-ui",
        "otel-collector",
        "tempo",
        "prometheus",
        "grafana",
    }
    assert expected_services == set(services.keys())

    for svc_name in expected_services:
        assert "healthcheck" in services[svc_name], f"{svc_name} missing healthcheck"

    assert (
        "127.0.0.1:8501:8080" in services["agriculture-research-app"]["ports"]
        or "8501:8080" in services["agriculture-research-app"]["ports"]
    )
    assert "127.0.0.1:4317:4317" in services["otel-collector"]["ports"]
    assert "127.0.0.1:4318:4318" in services["otel-collector"]["ports"]
    assert "127.0.0.1:3200:3200" in services["tempo"]["ports"]
    assert "127.0.0.1:9090:9090" in services["prometheus"]["ports"]
    assert "127.0.0.1:3000:3000" in services["grafana"]["ports"]
    assert services["grafana"]["environment"]["GF_AUTH_ANONYMOUS_ENABLED"] == "true"
    assert services["grafana"]["environment"]["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Editor"
    assert {"tempo_data", "prometheus_data", "grafana_data"}.issubset(
        set(compose_data["volumes"].keys())
    )

    collector_cfg = yaml.safe_load(
        (REPO_ROOT / "observability/otel-collector/config.yaml").read_text(encoding="utf-8")
    )
    assert "memory_limiter" in collector_cfg["processors"]
    assert "batch" in collector_cfg["processors"]
    assert collector_cfg["exporters"]["prometheus"]["add_metric_suffixes"] is False

    tempo_cfg = yaml.safe_load(
        (REPO_ROOT / "observability/tempo/tempo.yaml").read_text(encoding="utf-8")
    )
    assert tempo_cfg["server"]["http_listen_port"] == 3200
    assert tempo_cfg["storage"]["trace"]["backend"] == "local"

    prom_cfg = yaml.safe_load(
        (REPO_ROOT / "observability/prometheus/prometheus.yml").read_text(encoding="utf-8")
    )
    jobs = {sc["job_name"] for sc in prom_cfg["scrape_configs"]}
    assert "agriculture-research-otel-collector" in jobs

    ds_cfg = yaml.safe_load(
        (REPO_ROOT / "observability/grafana/provisioning/datasources/datasources.yaml").read_text(
            encoding="utf-8"
        )
    )
    ds_uids = {d["uid"] for d in ds_cfg["datasources"]}
    assert ds_uids == {"prometheus", "tempo"}

    dash_json = json.loads(
        (
            REPO_ROOT / "observability/grafana/dashboards/agriculture-research-overview.json"
        ).read_text(encoding="utf-8")
    )
    assert dash_json["uid"] == "agriculture-research-overview"
    assert dash_json["title"] == "Agriculture Research Assistant — Overview"
    assert len(dash_json["panels"]) >= 16

    traces_dash_json = json.loads(
        (REPO_ROOT / "observability/grafana/dashboards/agriculture-research-traces.json").read_text(
            encoding="utf-8"
        )
    )
    assert traces_dash_json["uid"] == "agriculture-research-traces"
    assert traces_dash_json["title"] == "Agriculture Research Assistant — Trace Explorer"
    assert len(traces_dash_json["panels"]) >= 5


def test_run_all_script_syntax_and_help_and_invalid_command() -> None:
    script = REPO_ROOT / "scripts" / "run_all.sh"
    assert script.exists()

    syntax = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr

    help_res = subprocess.run(
        ["bash", str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0
    assert "./scripts/run_all.sh" in help_res.stdout

    bad_cmd = subprocess.run(
        ["bash", str(script), "nonexistent-subcommand"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cmd.returncode != 0
    assert "Unknown command" in bad_cmd.stderr
