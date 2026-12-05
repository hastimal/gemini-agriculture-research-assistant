"""OpenTelemetry traces, metrics, OTLP export, redaction guardrails, and in-memory trace store."""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import CallbackOptions, Histogram, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, StatusCode, Tracer

from agriculture_research.config import Settings, get_settings, is_sensitive_key, redact_secrets

logger = logging.getLogger("agriculture_research.telemetry")

_TRACER_NAME = "agriculture_research"
_METER_NAME = "agriculture_research"

LATENCY_HISTOGRAM_BUCKETS: tuple[float, ...] = (
    0.002,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)

# Strictly bounded trace attribute prefixes / exact names permitted on spans.
ALLOWED_TRACE_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "service.name",
        "service.version",
        "deployment.environment",
        "research.mode",
        "research.question_count",
        "research.query_count",
        "research.query_id",
        "research.question_id",
        "research.source_count",
        "research.raw_source_count",
        "research.duplicate_merge_count",
        "research.evidence_count",
        "research.claim_count",
        "research.supported_claim_count",
        "research.partially_supported_claim_count",
        "research.conflicting_claim_count",
        "research.unknown_claim_count",
        "research.suppressed_claim_count",
        "research.missing_info_count",
        "research.provided_facts_count",
        "research.inferred_context_count",
        "workflow.run_id",
        "workflow.session_id",
        "workflow.stage",
        "workflow.status",
        "workflow.duration_ms",
        "workflow.surface",
        "chat.session_id",
        "chat.linked_run_id",
        "chat.linked_trace_id",
        "gen_ai.operation",
        "gen_ai.request.model",
        "adk.app_name",
        "adk.model",
        "adk.tool_name",
        "error.type",
    }
)

# Strictly bounded low-cardinality metric label keys and value validators.
ALLOWED_METRIC_LABEL_KEYS: frozenset[str] = frozenset(
    {
        "research_mode",
        "workflow_stage",
        "workflow_status",
        "error_type",
        "surface",
        "tool_name",
    }
)

_ALLOWED_STAGES: frozenset[str] = frozenset(
    {
        "workflow",
        "request_interpretation",
        "planning",
        "query_generation",
        "retrieval",
        "evidence_aggregation",
        "verification",
        "answer_composition",
        "gemini_call",
        "google_search_grounding",
        "adk_orchestration",
        "chat_turn",
        "adk_tool",
    }
)

_ALLOWED_STATUSES: frozenset[str] = frozenset(
    {
        "ok",
        "completed",
        "degraded",
        "failed",
        "error",
    }
)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

_init_lock = threading.Lock()
_initialized = False
_tracer_provider: TracerProvider | None = None
_meter_provider: MeterProvider | None = None
_in_memory_metric_reader: InMemoryMetricReader | None = None
_metrics_recorder: AgricultureMetricsRecorder | None = None
_active_otlp_endpoint: str | None = None


def normalize_otlp_http_base(endpoint: str | None) -> str | None:
    """Normalize an OTLP HTTP base endpoint (stripping trailing /v1/traces or /v1/metrics)."""
    if not endpoint or not endpoint.strip():
        return None
    cleaned = endpoint.strip().rstrip("/")
    for suffix in ("/v1/traces", "/v1/metrics"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
    return cleaned


def sanitize_telemetry_value(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Produce a bounded, secret-free, URL-free OpenTelemetry attribute value."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ""
        lowered = stripped.lower()
        if lowered.startswith(("http://", "https://")) or "://" in lowered:
            return None
        cleaned = redact_secrets(stripped, extra_secrets)
        if "[REDACTED]" in cleaned:
            return "[REDACTED]"
        # Bounded length to prevent accidental prompt, question, or excerpt leakage
        return cleaned[:80]
    return None


def sanitize_span_attributes(
    attributes: dict[str, Any] | None,
    extra_secrets: tuple[str, ...] = (),
) -> dict[str, bool | int | float | str]:
    """Filter span attributes strictly to bounded non-sensitive allowlisted keys."""
    if not attributes:
        return {}
    safe: dict[str, bool | int | float | str] = {}
    for raw_key, raw_val in attributes.items():
        key = str(raw_key).strip()
        if is_sensitive_key(key) or key not in ALLOWED_TRACE_ATTRIBUTE_KEYS:
            continue
        sanitized_val = sanitize_telemetry_value(raw_val, extra_secrets)
        if sanitized_val is not None:
            safe[key] = sanitized_val
    return safe


def sanitize_metric_labels(labels: dict[str, str] | None) -> dict[str, str]:
    """Enforce strict low-cardinality bounded labels on all Prometheus/OTLP metrics."""
    if not labels:
        return {}
    safe: dict[str, str] = {}
    for raw_key, raw_val in labels.items():
        key = str(raw_key).strip()
        if key not in ALLOWED_METRIC_LABEL_KEYS or is_sensitive_key(key):
            continue
        val = str(raw_val).strip()
        if not val or "://" in val.lower() or not _SAFE_TOKEN_RE.match(val):
            continue
        if key == "research_mode" and val in {"demo", "live"}:
            safe[key] = val
        elif key == "workflow_stage":
            safe[key] = val if val in _ALLOWED_STAGES else "other"
        elif key == "workflow_status":
            safe[key] = val if val in _ALLOWED_STATUSES else "other"
        elif key == "surface" and val in {"ui", "cli", "api"}:
            safe[key] = val
        elif key == "error_type":
            safe[key] = val[:48]
        elif key == "tool_name" and re.match(r"^[a-z0-9_]{1,48}$", val):
            safe[key] = val
    return safe


@dataclass(frozen=True)
class RecordedSpanView:
    """Immutable view of an OpenTelemetry span for in-application inspection."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    run_id: str
    started_at: str
    ended_at: str
    duration_ms: float
    status: str
    status_description: str | None
    attributes: dict[str, Any]
    error_message: str | None = None
    start_ns: int = 0
    end_ns: int = 0
    events: tuple[dict[str, Any], ...] = ()


class InMemoryTelemetryStore:
    """Bounded thread-safe store of OpenTelemetry spans grouped by workflow run_id."""

    _instance: InMemoryTelemetryStore | None = None
    _lock = threading.Lock()

    def __init__(self, max_runs: int = 50, max_spans_per_run: int = 100) -> None:
        self._max_runs = max_runs
        self._max_spans_per_run = max_spans_per_run
        self._rw_lock = threading.RLock()
        self._run_order: deque[str] = deque()
        self._spans_by_run: dict[str, list[RecordedSpanView]] = {}

    @classmethod
    def get_instance(cls, max_runs: int = 50) -> InMemoryTelemetryStore:
        """Return singleton store instance."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(max_runs=max_runs)
            return cls._instance

    def clear(self) -> None:
        """Clear all recorded runs and spans."""
        with self._rw_lock:
            self._run_order.clear()
            self._spans_by_run.clear()

    def record_readable_span(
        self,
        span: ReadableSpan,
        extra_secrets: tuple[str, ...] = (),
    ) -> RecordedSpanView:
        """Sanitize and store a completed OpenTelemetry ReadableSpan."""
        with self._rw_lock:
            raw_attrs = dict(span.attributes) if span.attributes else {}
            safe_attrs = sanitize_span_attributes(raw_attrs, extra_secrets)

            trace_hex = f"{span.context.trace_id:032x}" if span.context else "0" * 32
            span_hex = f"{span.context.span_id:016x}" if span.context else "0" * 16
            parent_hex = f"{span.parent.span_id:016x}" if span.parent else None
            run_id = str(safe_attrs.get("workflow.run_id") or f"trace_{trace_hex[:12]}")

            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            duration_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 2)
            started_at = datetime.fromtimestamp(start_ns / 1e9, tz=UTC).isoformat()
            ended_at = datetime.fromtimestamp(end_ns / 1e9, tz=UTC).isoformat()

            status_code = span.status.status_code
            status_str = "UNSET"
            if status_code == StatusCode.OK:
                status_str = "OK"
            elif status_code == StatusCode.ERROR:
                status_str = "ERROR"

            status_desc = (
                redact_secrets(span.status.description, extra_secrets)
                if span.status.description
                else None
            )
            error_type = safe_attrs.get("error.type")
            error_msg = str(error_type) if error_type else status_desc

            safe_events: list[dict[str, Any]] = []
            for ev in getattr(span, "events", ()) or ():
                ev_name = sanitize_telemetry_value(getattr(ev, "name", "event"), extra_secrets)
                ev_ts = getattr(ev, "timestamp", 0) or 0
                ev_attrs = sanitize_span_attributes(
                    dict(getattr(ev, "attributes", None) or {}),
                    extra_secrets,
                )
                safe_events.append(
                    {
                        "name": str(ev_name or "event"),
                        "timestamp_ns": int(ev_ts),
                        "attributes": ev_attrs,
                    }
                )

            view = RecordedSpanView(
                name=span.name,
                trace_id=trace_hex,
                span_id=span_hex,
                parent_span_id=parent_hex,
                run_id=run_id,
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=duration_ms,
                status=status_str,
                status_description=status_desc,
                attributes=safe_attrs,
                error_message=error_msg,
                start_ns=int(start_ns),
                end_ns=int(end_ns),
                events=tuple(safe_events),
            )

            if run_id not in self._spans_by_run:
                if len(self._run_order) >= self._max_runs:
                    evicted = self._run_order.popleft()
                    self._spans_by_run.pop(evicted, None)
                self._run_order.append(run_id)
                self._spans_by_run[run_id] = []

            if len(self._spans_by_run[run_id]) < self._max_spans_per_run:
                self._spans_by_run[run_id].append(view)

            return view

    def get_spans_for_run(self, run_id: str) -> list[RecordedSpanView]:
        """Return recorded spans for a specific workflow run_id in completion order."""
        with self._rw_lock:
            return list(self._spans_by_run.get(run_id, []))

    def get_spans_for_trace(self, trace_id: str) -> list[RecordedSpanView]:
        """Return recorded spans matching a 32-char hex trace_id across stored runs."""
        cleaned = trace_id.strip().lower()
        if not cleaned:
            return []
        with self._rw_lock:
            matched: list[RecordedSpanView] = []
            for spans in self._spans_by_run.values():
                for s in spans:
                    if s.trace_id.lower() == cleaned:
                        matched.append(s)
            matched.sort(key=lambda item: (item.start_ns, item.span_id))
            return matched

    def list_recent_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return summary metadata for recent traces recorded in memory."""
        with self._rw_lock:
            by_trace: dict[str, list[RecordedSpanView]] = {}
            for run_id in reversed(self._run_order):
                for s in self._spans_by_run.get(run_id, []):
                    if s.trace_id and s.trace_id != "0" * 32:
                        by_trace.setdefault(s.trace_id, []).append(s)
            summaries: list[dict[str, Any]] = []
            for tid, spans in by_trace.items():
                root = next((sp for sp in spans if sp.parent_span_id is None), spans[0])
                has_err = any(sp.status == "ERROR" for sp in spans)
                summaries.append(
                    {
                        "trace_id": tid,
                        "run_id": root.run_id,
                        "root_span_name": root.name,
                        "started_at": root.started_at,
                        "duration_ms": root.duration_ms,
                        "span_count": len(spans),
                        "status": "ERROR" if has_err else root.status,
                        "mode": str(root.attributes.get("research.mode", "demo")),
                    }
                )
                if len(summaries) >= limit:
                    break
            return summaries

    def list_run_ids(self) -> list[str]:
        """Return recorded run IDs from newest to oldest."""
        with self._rw_lock:
            return list(reversed(self._run_order))


class _StoreSpanProcessor(SpanProcessor):
    """OpenTelemetry SpanProcessor forwarding completed spans to InMemoryTelemetryStore."""

    def __init__(self, store: InMemoryTelemetryStore) -> None:
        self._store = store

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        settings = get_settings()
        key = settings.resolved_api_key()
        secrets = (key,) if key else ()
        self._store.record_readable_span(span, extra_secrets=secrets)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class AgricultureMetricsRecorder:
    """Thread-safe OpenTelemetry metrics recorder (counters, histograms, and gauges)."""

    def __init__(self, meter: metrics.Meter) -> None:
        self._lock = threading.RLock()
        # Keyed by (research_mode, surface) -> latest run snapshot counts
        self._latest_funnel: dict[tuple[str, str], dict[str, int]] = {}

        # Counters
        self.workflow_runs_total = meter.create_counter(
            name="agriculture_research_workflow_runs_total",
            unit="1",
            description="Total crop research workflow executions started.",
        )
        self.workflow_success_total = meter.create_counter(
            name="agriculture_research_workflow_success_total",
            unit="1",
            description="Total crop research workflow executions completed successfully.",
        )
        self.workflow_failures_total = meter.create_counter(
            name="agriculture_research_workflow_failures_total",
            unit="1",
            description="Total crop research workflow executions that failed.",
        )
        self.stage_failures_total = meter.create_counter(
            name="agriculture_research_stage_failures_total",
            unit="1",
            description="Total stage-level errors or degraded executions.",
        )
        self.claims_total = meter.create_counter(
            name="agriculture_research_claims_total",
            unit="1",
            description="Total candidate claims evaluated by the deterministic verifier.",
        )
        self.claims_supported = meter.create_counter(
            name="agriculture_research_claims_supported",
            unit="1",
            description="Total claims verified as SUPPORTED.",
        )
        self.claims_partially_supported = meter.create_counter(
            name="agriculture_research_claims_partially_supported",
            unit="1",
            description="Total claims verified as PARTIALLY_SUPPORTED.",
        )
        self.claims_conflicting = meter.create_counter(
            name="agriculture_research_claims_conflicting",
            unit="1",
            description="Total claims verified as CONFLICTING.",
        )
        self.claims_unknown = meter.create_counter(
            name="agriculture_research_claims_unknown",
            unit="1",
            description="Total claims verified as UNKNOWN.",
        )
        self.unsupported_claims_suppressed = meter.create_counter(
            name="agriculture_research_unsupported_claims_suppressed",
            unit="1",
            description="Total claims suppressed from established findings.",
        )
        self.grounding_failures_total = meter.create_counter(
            name="agriculture_research_grounding_failures_total",
            unit="1",
            description=(
                "Total Google Search grounding retrieval failures or empty-source responses."
            ),
        )
        self.agent_chat_turns_total = meter.create_counter(
            name="agriculture_research_agent_chat_turns_total",
            unit="1",
            description="Total Research Agent conversational turns executed.",
        )
        self.agent_tool_calls_total = meter.create_counter(
            name="agriculture_research_agent_tool_calls_total",
            unit="1",
            description="Total Research Agent grounded tool invocations.",
        )
        self.agent_tool_failures_total = meter.create_counter(
            name="agriculture_research_agent_tool_failures_total",
            unit="1",
            description="Total Research Agent tool invocation failures.",
        )

        # Histograms
        self.workflow_duration_seconds: Histogram = meter.create_histogram(
            name="agriculture_research_workflow_duration_seconds",
            unit="s",
            description="End-to-end duration of crop research workflow runs in seconds.",
        )
        self.stage_duration_seconds: Histogram = meter.create_histogram(
            name="agriculture_research_stage_duration_seconds",
            unit="s",
            description="Duration of individual crop research workflow stages in seconds.",
        )
        self.gemini_duration_seconds: Histogram = meter.create_histogram(
            name="agriculture_research_gemini_duration_seconds",
            unit="s",
            description="Duration of Gemini Interactions API calls in seconds.",
        )

        # Observable Gauges (latest run funnel values per mode & surface)
        meter.create_observable_gauge(
            name="agriculture_research_questions_generated",
            callbacks=[self._observe_field("questions")],
            unit="1",
            description="Number of research questions generated in the latest workflow run.",
        )
        meter.create_observable_gauge(
            name="agriculture_research_queries_generated",
            callbacks=[self._observe_field("queries")],
            unit="1",
            description="Number of search queries generated in the latest workflow run.",
        )
        meter.create_observable_gauge(
            name="agriculture_research_sources_retrieved",
            callbacks=[self._observe_field("sources_retrieved")],
            unit="1",
            description=(
                "Raw source hits retrieved prior to deduplication in the latest workflow run."
            ),
        )
        meter.create_observable_gauge(
            name="agriculture_research_sources_deduplicated",
            callbacks=[self._observe_field("sources_deduplicated")],
            unit="1",
            description="Unique normalized sources after deduplication in the latest workflow run.",
        )
        meter.create_observable_gauge(
            name="agriculture_research_evidence_items",
            callbacks=[self._observe_field("evidence_items")],
            unit="1",
            description="Normalized evidence items collected in the latest workflow run.",
        )

    def _observe_field(self, field_key: str) -> Any:
        def _callback(_options: CallbackOptions) -> Iterable[Observation]:
            with self._lock:
                snapshot = dict(self._latest_funnel)
            for (mode, surface), values in snapshot.items():
                if field_key in values:
                    yield Observation(
                        value=values[field_key],
                        attributes=sanitize_metric_labels(
                            {"research_mode": mode, "surface": surface}
                        ),
                    )

        return _callback

    def record_workflow_start(self, *, mode: str, surface: str = "api") -> None:
        labels = sanitize_metric_labels({"research_mode": mode, "surface": surface})
        self.workflow_runs_total.add(1, attributes=labels)

    def record_workflow_success(
        self,
        *,
        mode: str,
        status: str,
        duration_seconds: float,
        surface: str = "api",
    ) -> None:
        base_labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.workflow_success_total.add(1, attributes=base_labels)
        self.workflow_duration_seconds.record(max(0.0, duration_seconds), attributes=base_labels)

    def record_workflow_failure(
        self,
        *,
        mode: str,
        error_type: str,
        duration_seconds: float,
        surface: str = "api",
    ) -> None:
        fail_labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "error_type": error_type,
                "surface": surface,
            }
        )
        dur_labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "workflow_status": "error",
                "surface": surface,
            }
        )
        self.workflow_failures_total.add(1, attributes=fail_labels)
        self.workflow_duration_seconds.record(max(0.0, duration_seconds), attributes=dur_labels)

    def record_stage_completion(
        self,
        *,
        mode: str,
        stage: str,
        status: str,
        duration_seconds: float,
        surface: str = "api",
    ) -> None:
        labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "workflow_stage": stage,
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.stage_duration_seconds.record(max(0.0, duration_seconds), attributes=labels)
        if status in {"failed", "error", "degraded"}:
            self.stage_failures_total.add(1, attributes=labels)

    def record_grounding_failure(
        self,
        *,
        mode: str,
        error_type: str,
        surface: str = "api",
    ) -> None:
        labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "error_type": error_type,
                "surface": surface,
            }
        )
        self.grounding_failures_total.add(1, attributes=labels)

    def record_gemini_duration(
        self,
        *,
        duration_seconds: float,
        stage: str = "gemini_call",
        status: str = "ok",
        surface: str = "api",
    ) -> None:
        labels = sanitize_metric_labels(
            {
                "research_mode": "live",
                "workflow_stage": stage,
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.gemini_duration_seconds.record(max(0.0, duration_seconds), attributes=labels)

    def record_agent_chat_turn(
        self,
        *,
        mode: str,
        status: str = "ok",
        duration_seconds: float = 0.0,
        surface: str = "ui",
    ) -> None:
        labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.agent_chat_turns_total.add(1, attributes=labels)
        stage_labels = sanitize_metric_labels(
            {
                "research_mode": mode,
                "workflow_stage": "chat_turn",
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.stage_duration_seconds.record(max(0.0, duration_seconds), attributes=stage_labels)

    def record_agent_tool_call(
        self,
        *,
        tool_name: str,
        mode: str,
        status: str = "ok",
        surface: str = "ui",
    ) -> None:
        labels = sanitize_metric_labels(
            {
                "tool_name": tool_name,
                "research_mode": mode,
                "workflow_status": status,
                "surface": surface,
            }
        )
        self.agent_tool_calls_total.add(1, attributes=labels)
        if status in {"error", "failed"}:
            self.agent_tool_failures_total.add(1, attributes=labels)

    def record_funnel_and_claims(
        self,
        *,
        mode: str,
        surface: str = "api",
        questions_count: int,
        queries_count: int,
        raw_sources_count: int,
        deduplicated_sources_count: int,
        evidence_items_count: int,
        claims_total_count: int,
        supported_count: int,
        partially_supported_count: int,
        conflicting_count: int,
        unknown_count: int,
        suppressed_count: int,
    ) -> None:
        safe = sanitize_metric_labels({"research_mode": mode, "surface": surface})
        safe_mode = safe.get("research_mode", "demo")
        safe_surface = safe.get("surface", "api")

        with self._lock:
            self._latest_funnel[(safe_mode, safe_surface)] = {
                "questions": max(0, questions_count),
                "queries": max(0, queries_count),
                "sources_retrieved": max(0, raw_sources_count),
                "sources_deduplicated": max(0, deduplicated_sources_count),
                "evidence_items": max(0, evidence_items_count),
            }

        if claims_total_count > 0:
            self.claims_total.add(claims_total_count, attributes=safe)
        if supported_count > 0:
            self.claims_supported.add(supported_count, attributes=safe)
        if partially_supported_count > 0:
            self.claims_partially_supported.add(partially_supported_count, attributes=safe)
        if conflicting_count > 0:
            self.claims_conflicting.add(conflicting_count, attributes=safe)
        if unknown_count > 0:
            self.claims_unknown.add(unknown_count, attributes=safe)
        if suppressed_count > 0:
            self.unsupported_claims_suppressed.add(suppressed_count, attributes=safe)


def _build_histogram_views() -> list[View]:
    aggregation = ExplicitBucketHistogramAggregation(boundaries=LATENCY_HISTOGRAM_BUCKETS)
    return [
        View(
            instrument_name="agriculture_research_workflow_duration_seconds",
            aggregation=aggregation,
        ),
        View(
            instrument_name="agriculture_research_stage_duration_seconds",
            aggregation=aggregation,
        ),
        View(
            instrument_name="agriculture_research_gemini_duration_seconds",
            aggregation=aggregation,
        ),
    ]


def init_telemetry(
    max_runs: int = 50,
    settings: Settings | None = None,
) -> InMemoryTelemetryStore:
    """Initialize TracerProvider and MeterProvider with in-memory and optional OTLP export."""
    global _initialized, _tracer_provider, _meter_provider
    global _in_memory_metric_reader, _metrics_recorder, _active_otlp_endpoint

    store = InMemoryTelemetryStore.get_instance(max_runs=max_runs)
    with _init_lock:
        if not _initialized:
            cfg = settings or get_settings()
            resource = Resource.create(
                {
                    "service.name": cfg.otel_service_name,
                    "service.version": cfg.otel_service_version,
                    "deployment.environment": cfg.otel_deployment_environment,
                }
            )

            tracer_provider = TracerProvider(resource=resource)
            tracer_provider.add_span_processor(_StoreSpanProcessor(store))

            metric_readers: list[MetricReader] = []
            mem_reader = InMemoryMetricReader()
            metric_readers.append(mem_reader)

            otlp_base = normalize_otlp_http_base(cfg.otel_exporter_otlp_endpoint)
            if otlp_base:
                try:
                    span_exporter = OTLPSpanExporter(
                        endpoint=f"{otlp_base}/v1/traces",
                        timeout=5.0,
                    )
                    tracer_provider.add_span_processor(
                        BatchSpanProcessor(
                            span_exporter,
                            max_queue_size=2048,
                            schedule_delay_millis=1000,
                            export_timeout_millis=5000,
                        )
                    )
                    metric_exporter = OTLPMetricExporter(
                        endpoint=f"{otlp_base}/v1/metrics",
                        timeout=5.0,
                    )
                    metric_readers.append(
                        PeriodicExportingMetricReader(
                            metric_exporter,
                            export_interval_millis=5000,
                            export_timeout_millis=5000,
                        )
                    )
                    _active_otlp_endpoint = otlp_base
                except Exception as exc:
                    logger.warning(
                        "OTLP exporter setup skipped; continuing with in-memory telemetry",
                        extra={"structured_data": {"error_type": type(exc).__name__}},
                    )

            meter_provider = MeterProvider(
                resource=resource,
                metric_readers=metric_readers,
                views=_build_histogram_views(),
            )

            # Set global providers when unconfigured; keep local references regardless
            with contextlib.suppress(Exception):
                trace.set_tracer_provider(tracer_provider)
            with contextlib.suppress(Exception):
                metrics.set_meter_provider(meter_provider)

            _tracer_provider = tracer_provider
            _meter_provider = meter_provider
            _in_memory_metric_reader = mem_reader
            _metrics_recorder = AgricultureMetricsRecorder(meter_provider.get_meter(_METER_NAME))
            _initialized = True
    return store


def get_tracer(name: str = _TRACER_NAME) -> Tracer:
    """Return initialized OpenTelemetry Tracer."""
    init_telemetry()
    assert _tracer_provider is not None
    return _tracer_provider.get_tracer(name)


def get_metrics_recorder() -> AgricultureMetricsRecorder:
    """Return initialized OpenTelemetry AgricultureMetricsRecorder."""
    init_telemetry()
    assert _metrics_recorder is not None
    return _metrics_recorder


def get_in_memory_metrics_data() -> Any:
    """Collect current OpenTelemetry MetricsData snapshot from InMemoryMetricReader."""
    init_telemetry()
    if _in_memory_metric_reader is None:
        return None
    return _in_memory_metric_reader.get_metrics_data()


def get_active_otlp_endpoint() -> str | None:
    """Return the normalized OTLP HTTP base endpoint if active, else None."""
    return _active_otlp_endpoint


def flush_telemetry(timeout_millis: int = 5000) -> None:
    """Flush pending OpenTelemetry spans and metrics to configured processors/readers."""
    if _tracer_provider is not None:
        with contextlib.suppress(Exception):
            _tracer_provider.force_flush(timeout_millis=timeout_millis)
    if _meter_provider is not None:
        with contextlib.suppress(Exception):
            _meter_provider.force_flush(timeout_millis=timeout_millis)


def reset_telemetry_for_tests(settings: Settings | None = None) -> InMemoryTelemetryStore:
    """Shut down and re-initialize providers cleanly inside automated tests."""
    global _initialized, _tracer_provider, _meter_provider
    global _in_memory_metric_reader, _metrics_recorder, _active_otlp_endpoint
    with _init_lock:
        if _tracer_provider is not None:
            with contextlib.suppress(Exception):
                _tracer_provider.shutdown()
        if _meter_provider is not None:
            with contextlib.suppress(Exception):
                _meter_provider.shutdown()
        _initialized = False
        _tracer_provider = None
        _meter_provider = None
        _in_memory_metric_reader = None
        _metrics_recorder = None
        _active_otlp_endpoint = None
    store = InMemoryTelemetryStore.get_instance()
    store.clear()
    return init_telemetry(settings=settings)


@contextlib.contextmanager
def workflow_span(
    name: str,
    *,
    run_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Generator[Span, None, None]:
    """Execute a workflow block inside a strictly bounded, secret-safe OpenTelemetry span."""
    tracer = get_tracer()
    settings = get_settings()
    key = settings.resolved_api_key()
    secrets = (key,) if key else ()

    raw_attrs: dict[str, Any] = {}
    if run_id:
        raw_attrs["workflow.run_id"] = run_id
    if attributes:
        raw_attrs.update(attributes)
    safe_attrs = sanitize_span_attributes(raw_attrs, secrets)

    t0 = time.perf_counter()
    with tracer.start_as_current_span(name, attributes=safe_attrs) as span:
        try:
            yield span
            if span.is_recording():
                elapsed_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
                span.set_attribute("workflow.duration_ms", elapsed_ms)
                if "workflow.status" not in safe_attrs:
                    span.set_attribute("workflow.status", "ok")
                span.set_status(StatusCode.OK)
        except Exception as exc:
            if span.is_recording():
                elapsed_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
                err_type = type(exc).__name__
                span.set_attribute("workflow.duration_ms", elapsed_ms)
                span.set_attribute("workflow.status", "error")
                span.set_attribute("error.type", err_type)
                # Never attach raw exception message/stacktrace to exported span attributes
                span.set_status(StatusCode.ERROR, description=err_type)
            raise
