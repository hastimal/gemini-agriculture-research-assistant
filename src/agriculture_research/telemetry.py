"""OpenTelemetry instrumentation, secret-safe span processing, and in-memory trace store."""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import Span, StatusCode, Tracer

from agriculture_research.config import get_settings, is_sensitive_key, redact_secrets

_TRACER_NAME = "agriculture_research"
_init_lock = threading.Lock()
_initialized = False


def sanitize_url(url: str) -> str:
    """Strip query parameters, fragments, and credentials from URLs in telemetry."""
    try:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return redact_secrets(url)
        host = parsed.netloc.split("@")[-1]
        return f"{parsed.scheme}://{host}{parsed.path}"
    except Exception:
        return "[REDACTED_URL]"


def sanitize_telemetry_value(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Produce an OpenTelemetry-safe attribute value stripped of secrets and raw prompts."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("http://", "https://")):
            return sanitize_url(stripped)
        cleaned = redact_secrets(stripped, extra_secrets)
        return cleaned[:500] + ("..." if len(cleaned) > 500 else "")
    if isinstance(value, (list, tuple)):
        return [
            sanitize_telemetry_value(item, extra_secrets)
            for item in value
            if item is not None and isinstance(item, (bool, int, float, str))
        ]
    if isinstance(value, dict):
        return f"<dict keys={len(value)}>"
    cleaned = redact_secrets(str(value), extra_secrets)
    return cleaned[:500]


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
            safe_attrs: dict[str, Any] = {}
            if span.attributes:
                for key, val in span.attributes.items():
                    key_str = str(key)
                    if is_sensitive_key(key_str):
                        continue
                    safe_attrs[key_str] = sanitize_telemetry_value(val, extra_secrets)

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

            error_msg: str | None = None
            for event in span.events or ():
                if event.name == "exception" and event.attributes:
                    raw_msg = event.attributes.get("exception.message")
                    if raw_msg:
                        error_msg = redact_secrets(str(raw_msg), extra_secrets)
                        break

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


def init_telemetry(max_runs: int = 50) -> InMemoryTelemetryStore:
    """Initialize OpenTelemetry TracerProvider with in-memory span capture."""
    global _initialized
    store = InMemoryTelemetryStore.get_instance(max_runs=max_runs)
    with _init_lock:
        if not _initialized:
            settings = get_settings()
            resource = Resource.create({"service.name": settings.otel_service_name})
            provider = TracerProvider(resource=resource)
            provider.add_span_processor(_StoreSpanProcessor(store))
            trace.set_tracer_provider(provider)
            _initialized = True
    return store


def get_tracer(name: str = _TRACER_NAME) -> Tracer:
    """Return initialized OpenTelemetry Tracer."""
    init_telemetry()
    return trace.get_tracer(name)


@contextlib.contextmanager
def workflow_span(
    name: str,
    *,
    run_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Generator[Span, None, None]:
    """Execute a workflow block inside a sanitized OpenTelemetry span."""
    tracer = get_tracer()
    settings = get_settings()
    key = settings.resolved_api_key()
    secrets = (key,) if key else ()

    safe_attrs: dict[str, Any] = {}
    if run_id:
        safe_attrs["workflow.run_id"] = run_id
    if attributes:
        for attr_key, attr_val in attributes.items():
            if not is_sensitive_key(attr_key):
                safe_attrs[attr_key] = sanitize_telemetry_value(attr_val, secrets)

    t0 = time.perf_counter()
    with tracer.start_as_current_span(name, attributes=safe_attrs) as span:
        try:
            yield span
            if span.is_recording():
                elapsed_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
                span.set_attribute("workflow.duration_ms", elapsed_ms)
                span.set_status(StatusCode.OK)
        except Exception as exc:
            if span.is_recording():
                elapsed_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
                span.set_attribute("workflow.duration_ms", elapsed_ms)
                safe_msg = redact_secrets(str(exc), secrets)
                span.set_status(StatusCode.ERROR, description=safe_msg)
                span.record_exception(exc, attributes={"exception.message": safe_msg})
            raise
