"""Tests for TempoClient OTLP parsing, span tree, waterfall calculations, and fallback."""

from __future__ import annotations

import base64
from typing import Any
from urllib.error import URLError

import pytest

from agriculture_research.config import Settings
from agriculture_research.demo import PRIMARY_DEMO_QUESTION
from agriculture_research.models import CropResearchRequest
from agriculture_research.telemetry import reset_telemetry_for_tests
from agriculture_research.tempo_client import (
    TempoClient,
    build_grafana_exact_trace_url,
    build_grafana_tempo_explore_url,
    build_span_tree_and_waterfall,
    parse_tempo_otlp_trace,
)
from agriculture_research.workflow import ResearchWorkflow


def _sample_tempo_otlp_payload(trace_hex: str, fake_secret: str) -> dict[str, Any]:
    root_span_b64 = base64.b64encode(bytes.fromhex("1111111111111111")).decode("ascii")
    child_span_b64 = base64.b64encode(bytes.fromhex("2222222222222222")).decode("ascii")
    grandchild_b64 = base64.b64encode(bytes.fromhex("3333333333333333")).decode("ascii")
    trace_b64 = base64.b64encode(bytes.fromhex(trace_hex)).decode("ascii")

    base_ns = 1_700_000_000_000_000_000
    return {
        "batches": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": {"stringValue": "gemini-agriculture-research-assistant"},
                        }
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": trace_b64,
                                "spanId": root_span_b64,
                                "name": "agriculture_research.workflow",
                                "startTimeUnixNano": str(base_ns),
                                "endTimeUnixNano": str(base_ns + 1_500_000_000),  # 1500 ms (slow)
                                "status": {"code": "STATUS_CODE_OK"},
                                "attributes": [
                                    {
                                        "key": "workflow.run_id",
                                        "value": {"stringValue": "agri_testrun01"},
                                    },
                                    {
                                        "key": "research.mode",
                                        "value": {"stringValue": "demo"},
                                    },
                                    {
                                        "key": "workflow.stage",
                                        "value": {"stringValue": "workflow"},
                                    },
                                    {
                                        "key": "gemini_api_key",
                                        "value": {"stringValue": fake_secret},
                                    },
                                    {
                                        "key": "raw_prompt",
                                        "value": {"stringValue": "secret user prompt"},
                                    },
                                ],
                            },
                            {
                                "traceId": trace_b64,
                                "spanId": child_span_b64,
                                "parentSpanId": root_span_b64,
                                "name": "agriculture_research.retrieval",
                                "startTimeUnixNano": str(base_ns + 100_000_000),
                                "endTimeUnixNano": str(base_ns + 900_000_000),  # 800 ms
                                "status": {"code": "STATUS_CODE_OK"},
                                "attributes": [
                                    {
                                        "key": "workflow.stage",
                                        "value": {"stringValue": "retrieval"},
                                    },
                                    {
                                        "key": "research.query_count",
                                        "value": {"intValue": "4"},
                                    },
                                ],
                            },
                            {
                                "traceId": trace_b64,
                                "spanId": grandchild_b64,
                                "parentSpanId": child_span_b64,
                                "name": "agriculture_research.query_retrieval",
                                "startTimeUnixNano": str(base_ns + 150_000_000),
                                "endTimeUnixNano": str(base_ns + 400_000_000),  # 250 ms
                                "status": {
                                    "code": "STATUS_CODE_ERROR",
                                    "message": f"Upstream failed with {fake_secret}",
                                },
                                "attributes": [
                                    {
                                        "key": "workflow.stage",
                                        "value": {"stringValue": "retrieval"},
                                    },
                                    {
                                        "key": "research.query_id",
                                        "value": {"stringValue": "SQ1"},
                                    },
                                    {
                                        "key": "error.type",
                                        "value": {"stringValue": "TimeoutError"},
                                    },
                                ],
                                "events": [
                                    {
                                        "name": "retry_scheduled",
                                        "timeUnixNano": str(base_ns + 200_000_000),
                                        "attributes": [
                                            {
                                                "key": "workflow.status",
                                                "value": {"stringValue": "degraded"},
                                            }
                                        ],
                                    }
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }


def test_parse_tempo_otlp_trace_hierarchy_waterfall_and_redaction() -> None:
    trace_hex = "abcd1234abcd1234abcd1234abcd1234"
    fake_secret = "AIza" + "TempoSecretValue00000000"
    payload = _sample_tempo_otlp_payload(trace_hex, fake_secret)

    nodes = parse_tempo_otlp_trace(
        payload,
        fallback_trace_id=trace_hex,
        extra_secrets=(fake_secret,),
    )
    assert len(nodes) == 3

    # Ensure sensitive attributes and secret values were stripped/redacted
    for node in nodes:
        assert "gemini_api_key" not in node.attributes
        assert "raw_prompt" not in node.attributes
        assert fake_secret not in str(node.model_dump())

    roots, waterfall, total_ms = build_span_tree_and_waterfall(nodes)
    assert len(roots) == 1
    assert total_ms == 1500.0
    assert len(waterfall) == 3

    # Verify depth-first hierarchy & offsets
    assert waterfall[0].depth == 0
    assert waterfall[0].start_offset_ms == 0.0
    assert waterfall[0].duration_ms == 1500.0
    assert waterfall[0].category == "slow"

    assert waterfall[1].depth == 1
    assert waterfall[1].start_offset_ms == 100.0
    assert waterfall[1].duration_ms == 800.0
    assert waterfall[1].category == "ok"

    assert waterfall[2].depth == 2
    assert waterfall[2].start_offset_ms == 150.0
    assert waterfall[2].duration_ms == 250.0
    assert waterfall[2].category == "error"
    assert waterfall[2].error_message == "TimeoutError"
    assert len(waterfall[2].events) == 1
    assert waterfall[2].events[0].offset_ms == 50.0


@pytest.mark.asyncio
async def test_tempo_client_falls_back_cleanly_to_in_memory_spans_when_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        GEMINI_API_KEY=None,
        AGRI_RESEARCH_MODE="demo",
        TEMPO_URL="http://127.0.0.1:39999",
        GRAFANA_URL="http://localhost:3000",
    )
    store = reset_telemetry_for_tests(settings)

    response = await ResearchWorkflow(settings=settings).run(
        CropResearchRequest(question=PRIMARY_DEMO_QUESTION, mode="demo")
    )
    assert response.trace.trace_id is not None

    def _always_offline(*_args: Any, **_kwargs: Any) -> Any:
        raise URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _always_offline)

    client = TempoClient(settings=settings, store=store)
    bundle = client.inspect_trace(
        trace_id=response.trace.trace_id,
        run_id=response.trace.run_id,
    )
    assert bundle.source_backend == "in_memory"
    assert bundle.tempo_reachable is False
    assert bundle.fallback_notice is not None
    assert "in-memory" in bundle.fallback_notice.lower()
    assert bundle.run_id == response.trace.run_id
    assert bundle.trace_id == response.trace.trace_id
    assert bundle.span_count >= 10  # workflow + 7 stages + 4 query_retrieval spans
    assert any(w.name == "agriculture_research.query_retrieval" for w in bundle.waterfall)

    exact_url = build_grafana_exact_trace_url("http://localhost:3000", response.trace.run_id)
    assert "http://localhost:3000/explore" in exact_url
    assert "schemaVersion=1" in exact_url
    general_url = build_grafana_tempo_explore_url("http://localhost:3000")
    assert "http://localhost:3000/explore" in general_url
    assert "gemini-agriculture-research-assistant" in general_url

    recent = client.search_recent_traces(limit=10)
    assert any(item.trace_id == response.trace.trace_id for item in recent)


def test_tempo_client_reads_live_tempo_payload_when_reachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_hex = "99998888777766665555444433332222"
    fake_secret = "AIza" + "MockTempoKey0000000000"
    settings = Settings(GEMINI_API_KEY=fake_secret, TEMPO_URL="http://tempo:3200")
    store = reset_telemetry_for_tests(settings)
    client = TempoClient(settings=settings, store=store)

    def _mock_http_get(path: str) -> tuple[dict[str, Any] | None, bool, str | None]:
        if path.startswith("/api/search"):
            return (
                {
                    "traces": [
                        {
                            "traceID": trace_hex,
                            "rootTraceName": "agriculture_research.workflow",
                            "startTimeUnixNano": "1700000000000000000",
                            "durationMs": 420.5,
                            "spanSet": {"matched": 3},
                        }
                    ]
                },
                True,
                None,
            )
        if path == "/api/traces/missing0000000000000000000000000":
            return None, True, "Trace is not yet indexed or has expired in Tempo."
        assert path == f"/api/traces/{trace_hex}"
        return _sample_tempo_otlp_payload(trace_hex, fake_secret), True, None

    monkeypatch.setattr(client, "_http_get_json", _mock_http_get)
    bundle = client.inspect_trace(trace_id=trace_hex)
    assert bundle.source_backend == "tempo"
    assert bundle.tempo_reachable is True
    assert bundle.fallback_notice is None
    assert bundle.run_id == "agri_testrun01"
    assert bundle.span_count == 3
    assert bundle.error_span_count == 1
    assert bundle.slow_span_count == 1

    not_found = client.inspect_trace(trace_id="missing0000000000000000000000000")
    assert not_found.source_backend == "not_found"
    assert not_found.tempo_reachable is True

    recent = client.search_recent_traces(limit=5)
    assert len(recent) >= 1
    assert recent[0].trace_id == trace_hex
    assert recent[0].source_backend == "tempo"
    assert client.check_ready() is False
