"""Server-side Tempo trace query client, OTLP JSON parser, span tree, and waterfall builder."""

from __future__ import annotations

import base64
import json
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.error import HTTPError, URLError

from pydantic import BaseModel, Field

from agriculture_research.config import Settings, get_settings, redact_secrets
from agriculture_research.telemetry import (
    InMemoryTelemetryStore,
    RecordedSpanView,
    sanitize_span_attributes,
    sanitize_telemetry_value,
)

SLOW_SPAN_THRESHOLD_MS = 1000.0


class TraceSpanEvent(BaseModel):
    """Sanitized OpenTelemetry span event surfaced in the Span Details inspector."""

    name: str
    timestamp_iso: str
    offset_ms: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceSpanNode(BaseModel):
    """Hierarchical OpenTelemetry span node with tree depth and waterfall offsets."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    service_name: str = "gemini-agriculture-research-assistant"
    stage: str = "workflow"
    status: str = "OK"
    status_description: str | None = None
    error_message: str | None = None
    started_at: str = ""
    ended_at: str = ""
    start_ns: int = 0
    end_ns: int = 0
    start_offset_ms: float = 0.0
    end_offset_ms: float = 0.0
    duration_ms: float = 0.0
    depth: int = 0
    is_slow: bool = False
    is_error: bool = False
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[TraceSpanEvent] = Field(default_factory=list)
    children: list[TraceSpanNode] = Field(default_factory=list)


class WaterfallItem(BaseModel):
    """Flattened depth-first waterfall bar row for Gantt/timeline rendering."""

    order: int
    span_id: str
    parent_span_id: str | None = None
    label: str
    name: str
    stage: str
    depth: int
    start_offset_ms: float
    end_offset_ms: float
    duration_ms: float
    pct_of_trace: float
    status: str
    category: Literal["ok", "slow", "error"]
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[TraceSpanEvent] = Field(default_factory=list)
    error_message: str | None = None


class TraceSummaryItem(BaseModel):
    """Compact summary entry for trace selector lists and recent-traces tables."""

    trace_id: str
    run_id: str = ""
    root_span_name: str = "agriculture_research.workflow"
    started_at: str = ""
    duration_ms: float = 0.0
    span_count: int = 0
    status: str = "OK"
    mode: str = "demo"
    source_backend: Literal["tempo", "in_memory"] = "in_memory"


class TraceInspectionBundle(BaseModel):
    """Complete trace inspection payload for the Streamlit Traces tab."""

    trace_id: str
    run_id: str = ""
    source_backend: Literal["tempo", "in_memory", "not_found"] = "in_memory"
    tempo_reachable: bool = False
    fallback_notice: str | None = None
    service_name: str = "gemini-agriculture-research-assistant"
    root_span_name: str = ""
    mode: str = "demo"
    status: str = "OK"
    started_at: str = ""
    total_duration_ms: float = 0.0
    span_count: int = 0
    error_span_count: int = 0
    slow_span_count: int = 0
    roots: list[TraceSpanNode] = Field(default_factory=list)
    waterfall: list[WaterfallItem] = Field(default_factory=list)
    grafana_trace_url: str = ""
    grafana_explorer_url: str = ""


def _decode_otel_id(raw_id: Any, expected_hex_len: int) -> str:
    """Decode an OTLP JSON traceId (32 hex) or spanId (16 hex) from hex or base64."""
    if not raw_id:
        return ""
    text = str(raw_id).strip()
    if not text:
        return ""
    lower = text.lower()
    if len(lower) == expected_hex_len and all(ch in "0123456789abcdef" for ch in lower):
        if set(lower) == {"0"}:
            return ""
        return lower
    try:
        padded = text + "=" * ((4 - len(text) % 4) % 4)
        decoded = base64.b64decode(padded, validate=False)
        hex_str = decoded.hex().lower()
        if len(hex_str) == expected_hex_len:
            return "" if set(hex_str) == {"0"} else hex_str
    except Exception:
        return ""
    return lower if set(lower) != {"0"} else ""


def _extract_otlp_any_value(val_obj: Any) -> Any:
    """Extract primitive Python value from an OTLP JSON AnyValue object."""
    if not isinstance(val_obj, dict):
        return val_obj
    if "stringValue" in val_obj:
        return str(val_obj["stringValue"])
    if "intValue" in val_obj:
        try:
            return int(val_obj["intValue"])
        except (TypeError, ValueError):
            return 0
    if "doubleValue" in val_obj:
        try:
            return float(val_obj["doubleValue"])
        except (TypeError, ValueError):
            return 0.0
    if "boolValue" in val_obj:
        return bool(val_obj["boolValue"])
    return None


def _parse_otlp_attributes(
    raw_attrs: Any,
    extra_secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Convert OTLP JSON key-value list into sanitized allowlisted span attributes."""
    if not isinstance(raw_attrs, list):
        return {}
    unpacked: dict[str, Any] = {}
    for item in raw_attrs:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        if not key:
            continue
        val = _extract_otlp_any_value(item.get("value"))
        if val is not None:
            unpacked[key] = val
    return dict(sanitize_span_attributes(unpacked, extra_secrets))


def parse_tempo_otlp_trace(
    payload: dict[str, Any],
    *,
    fallback_trace_id: str = "",
    extra_secrets: tuple[str, ...] = (),
) -> list[TraceSpanNode]:
    """Parse a Tempo `/api/traces/<trace_id>` OTLP JSON payload into sanitized `TraceSpanNode`s."""
    batches = payload.get("batches") or payload.get("resourceSpans") or []
    if not isinstance(batches, list):
        return []

    nodes: list[TraceSpanNode] = []
    for batch in batches:
        if not isinstance(batch, dict):
            continue
        resource = batch.get("resource") or {}
        res_attrs = _parse_otlp_attributes(resource.get("attributes"), extra_secrets)
        service_name = str(res_attrs.get("service.name") or "gemini-agriculture-research-assistant")

        scope_spans = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
        if not isinstance(scope_spans, list):
            continue

        for scope_block in scope_spans:
            if not isinstance(scope_block, dict):
                continue
            spans = scope_block.get("spans") or []
            if not isinstance(spans, list):
                continue

            for raw_span in spans:
                if not isinstance(raw_span, dict):
                    continue
                t_hex = (
                    _decode_otel_id(raw_span.get("traceId"), 32)
                    or fallback_trace_id.strip().lower()
                )
                s_hex = _decode_otel_id(raw_span.get("spanId"), 16)
                p_hex = _decode_otel_id(raw_span.get("parentSpanId"), 16) or None
                if not s_hex:
                    continue

                try:
                    start_ns = int(raw_span.get("startTimeUnixNano") or 0)
                except (TypeError, ValueError):
                    start_ns = 0
                try:
                    end_ns = int(raw_span.get("endTimeUnixNano") or start_ns)
                except (TypeError, ValueError):
                    end_ns = start_ns
                end_ns = max(end_ns, start_ns)
                duration_ms = round((end_ns - start_ns) / 1_000_000.0, 2)

                started_iso = (
                    datetime.fromtimestamp(start_ns / 1e9, tz=UTC).isoformat()
                    if start_ns > 0
                    else ""
                )
                ended_iso = (
                    datetime.fromtimestamp(end_ns / 1e9, tz=UTC).isoformat() if end_ns > 0 else ""
                )

                safe_attrs = _parse_otlp_attributes(raw_span.get("attributes"), extra_secrets)
                for rk, rv in res_attrs.items():
                    safe_attrs.setdefault(rk, rv)

                status_obj = raw_span.get("status") or {}
                raw_code = status_obj.get("code")
                status_str = "OK"
                if raw_code in (2, "STATUS_CODE_ERROR", "ERROR", "error"):
                    status_str = "ERROR"
                elif raw_code in (0, "STATUS_CODE_UNSET", "UNSET", None):
                    wf_st = str(safe_attrs.get("workflow.status") or "").lower()
                    status_str = "ERROR" if wf_st in {"error", "failed"} else "OK"

                raw_msg = status_obj.get("message")
                status_desc = redact_secrets(str(raw_msg), extra_secrets)[:120] if raw_msg else None
                err_attr = safe_attrs.get("error.type")
                err_msg = str(err_attr) if err_attr else status_desc

                events_out: list[TraceSpanEvent] = []
                for raw_ev in raw_span.get("events") or []:
                    if not isinstance(raw_ev, dict):
                        continue
                    ev_name = sanitize_telemetry_value(raw_ev.get("name") or "event", extra_secrets)
                    try:
                        ev_ns = int(raw_ev.get("timeUnixNano") or start_ns)
                    except (TypeError, ValueError):
                        ev_ns = start_ns
                    ev_iso = (
                        datetime.fromtimestamp(ev_ns / 1e9, tz=UTC).isoformat() if ev_ns > 0 else ""
                    )
                    ev_offset = round(max(0.0, (ev_ns - start_ns) / 1_000_000.0), 2)
                    events_out.append(
                        TraceSpanEvent(
                            name=str(ev_name or "event"),
                            timestamp_iso=ev_iso,
                            offset_ms=ev_offset,
                            attributes=_parse_otlp_attributes(
                                raw_ev.get("attributes"), extra_secrets
                            ),
                        )
                    )

                span_name = str(raw_span.get("name") or "span")
                stage = str(safe_attrs.get("workflow.stage") or "workflow")
                is_err = status_str == "ERROR" or str(
                    safe_attrs.get("workflow.status", "")
                ).lower() in {"error", "failed"}

                nodes.append(
                    TraceSpanNode(
                        trace_id=t_hex,
                        span_id=s_hex,
                        parent_span_id=p_hex,
                        name=span_name,
                        service_name=service_name,
                        stage=stage,
                        status="ERROR" if is_err else status_str,
                        status_description=status_desc,
                        error_message=err_msg if is_err else None,
                        started_at=started_iso,
                        ended_at=ended_iso,
                        start_ns=start_ns,
                        end_ns=end_ns,
                        duration_ms=duration_ms,
                        is_slow=duration_ms >= SLOW_SPAN_THRESHOLD_MS,
                        is_error=is_err,
                        attributes=safe_attrs,
                        events=events_out,
                    )
                )

    return nodes


def convert_recorded_spans(views: list[RecordedSpanView]) -> list[TraceSpanNode]:
    """Convert in-memory `RecordedSpanView` records into `TraceSpanNode` objects."""
    nodes: list[TraceSpanNode] = []
    for v in views:
        is_err = v.status == "ERROR" or str(v.attributes.get("workflow.status", "")).lower() in {
            "error",
            "failed",
        }
        ev_models: list[TraceSpanEvent] = []
        for ev in v.events:
            ev_ns = int(ev.get("timestamp_ns") or v.start_ns or 0)
            ev_iso = datetime.fromtimestamp(ev_ns / 1e9, tz=UTC).isoformat() if ev_ns > 0 else ""
            ev_off = round(max(0.0, (ev_ns - v.start_ns) / 1_000_000.0), 2) if v.start_ns else 0.0
            ev_models.append(
                TraceSpanEvent(
                    name=str(ev.get("name") or "event"),
                    timestamp_iso=ev_iso,
                    offset_ms=ev_off,
                    attributes=dict(ev.get("attributes") or {}),
                )
            )

        nodes.append(
            TraceSpanNode(
                trace_id=v.trace_id,
                span_id=v.span_id,
                parent_span_id=v.parent_span_id,
                name=v.name,
                service_name=str(
                    v.attributes.get("service.name") or "gemini-agriculture-research-assistant"
                ),
                stage=str(v.attributes.get("workflow.stage") or "workflow"),
                status="ERROR" if is_err else (v.status if v.status != "UNSET" else "OK"),
                status_description=v.status_description,
                error_message=v.error_message if is_err else None,
                started_at=v.started_at,
                ended_at=v.ended_at,
                start_ns=v.start_ns,
                end_ns=v.end_ns,
                duration_ms=v.duration_ms,
                is_slow=v.duration_ms >= SLOW_SPAN_THRESHOLD_MS,
                is_error=is_err,
                attributes=dict(v.attributes),
                events=ev_models,
            )
        )
    return nodes


def build_span_tree_and_waterfall(
    flat_nodes: list[TraceSpanNode],
) -> tuple[list[TraceSpanNode], list[WaterfallItem], float]:
    """Assemble parent-child hierarchy, compute relative offsets, and flatten waterfall rows."""
    if not flat_nodes:
        return [], [], 0.0

    # Deduplicate by span_id while preserving deterministic start_ns order
    by_id: dict[str, TraceSpanNode] = {}
    for node in sorted(flat_nodes, key=lambda n: (n.start_ns, n.span_id)):
        cloned = node.model_copy(deep=True)
        cloned.children = []
        by_id[cloned.span_id] = cloned

    valid_starts = [n.start_ns for n in by_id.values() if n.start_ns > 0]
    min_start_ns = min(valid_starts) if valid_starts else 0
    valid_ends = [n.end_ns for n in by_id.values() if n.end_ns > 0]
    max_end_ns = max(valid_ends) if valid_ends else min_start_ns

    for node in by_id.values():
        if min_start_ns > 0 and node.start_ns >= min_start_ns:
            node.start_offset_ms = round((node.start_ns - min_start_ns) / 1_000_000.0, 2)
            node.end_offset_ms = round(
                max(node.start_offset_ms, (node.end_ns - min_start_ns) / 1_000_000.0),
                2,
            )
        else:
            node.start_offset_ms = 0.0
            node.end_offset_ms = round(node.duration_ms, 2)

    roots: list[TraceSpanNode] = []
    for node in sorted(by_id.values(), key=lambda n: (n.start_offset_ms, n.name)):
        if node.parent_span_id and node.parent_span_id in by_id:
            by_id[node.parent_span_id].children.append(node)
        else:
            roots.append(node)

    def _sort_children(curr: TraceSpanNode, depth: int) -> None:
        curr.depth = depth
        curr.children.sort(key=lambda c: (c.start_offset_ms, c.name))
        for child in curr.children:
            _sort_children(child, depth + 1)

    for r in roots:
        _sort_children(r, 0)

    span_window_ms = (
        round((max_end_ns - min_start_ns) / 1_000_000.0, 2) if max_end_ns > min_start_ns else 0.0
    )
    max_node_end = max((n.end_offset_ms for n in by_id.values()), default=0.0)
    total_duration_ms = round(max(span_window_ms, max_node_end), 2)
    denom = total_duration_ms if total_duration_ms > 0 else 1.0

    waterfall: list[WaterfallItem] = []

    def _flatten(curr: TraceSpanNode) -> None:
        idx = len(waterfall) + 1
        indent = "  " * curr.depth + ("└─ " if curr.depth > 0 else "")
        short_name = curr.name.removeprefix("agriculture_research.")
        qid = curr.attributes.get("research.query_id")
        tool_nm = curr.attributes.get("adk.tool_name")
        suffix = f" [{qid}]" if qid else (f" ({tool_nm})" if tool_nm else "")
        cat: Literal["ok", "slow", "error"] = (
            "error" if curr.is_error else ("slow" if curr.is_slow else "ok")
        )
        # Ensure zero-ms spans remain visible as a hairline bar on timeline charts
        visual_end = (
            curr.end_offset_ms
            if curr.end_offset_ms > curr.start_offset_ms
            else round(curr.start_offset_ms + max(0.15, total_duration_ms * 0.008), 2)
        )
        waterfall.append(
            WaterfallItem(
                order=idx,
                span_id=curr.span_id,
                parent_span_id=curr.parent_span_id,
                label=f"{idx:02d}. {indent}{short_name}{suffix}",
                name=curr.name,
                stage=curr.stage,
                depth=curr.depth,
                start_offset_ms=curr.start_offset_ms,
                end_offset_ms=visual_end,
                duration_ms=curr.duration_ms,
                pct_of_trace=round(min(100.0, (curr.duration_ms / denom) * 100.0), 1),
                status=curr.status,
                category=cat,
                attributes=dict(curr.attributes),
                events=list(curr.events),
                error_message=curr.error_message,
            )
        )
        for child in curr.children:
            _flatten(child)

    for r in roots:
        _flatten(r)

    return roots, waterfall, total_duration_ms


def build_grafana_tempo_explore_url(
    grafana_base_url: str,
    traceql_query: str = '{ resource.service.name = "gemini-agriculture-research-assistant" }',
) -> str:
    """Build a Grafana Explore URL preconfigured for Tempo TraceQL search."""
    base = grafana_base_url.rstrip("/")
    panes = {
        "tracePane": {
            "datasource": "tempo",
            "queries": [
                {
                    "refId": "A",
                    "datasource": {"type": "tempo", "uid": "tempo"},
                    "queryType": "traceql",
                    "query": traceql_query,
                    "limit": 25,
                }
            ],
            "range": {"from": "now-6h", "to": "now"},
        }
    }
    encoded = urllib.parse.quote(json.dumps(panes, separators=(",", ":")), safe="")
    return f"{base}/explore?schemaVersion=1&panes={encoded}&orgId=1"


def build_grafana_exact_trace_url(grafana_base_url: str, trace_id: str | None) -> str:
    """Build a direct Grafana Explore URL opening the exact Tempo trace ID."""
    cleaned = (trace_id or "").strip().lower()
    if not cleaned:
        return build_grafana_tempo_explore_url(grafana_base_url)
    return build_grafana_tempo_explore_url(grafana_base_url, traceql_query=cleaned)


def build_grafana_trace_explorer_url(grafana_base_url: str) -> str:
    """Build a direct link to the provisioned Grafana Trace Explorer dashboard."""
    base = grafana_base_url.rstrip("/")
    return f"{base}/d/agriculture-research-traces"


class TempoClient:
    """Server-side client querying Grafana Tempo HTTP API with in-memory fallback."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: InMemoryTelemetryStore | None = None,
        timeout_seconds: float = 2.0,
    ) -> None:
        self._settings = settings or get_settings()
        self._store = store or InMemoryTelemetryStore.get_instance()
        self._timeout = timeout_seconds

    @property
    def base_url(self) -> str:
        raw = self._settings.tempo_internal_url or self._settings.tempo_url
        return raw.rstrip("/")

    def _secrets(self) -> tuple[str, ...]:
        key = self._settings.resolved_api_key()
        return (key,) if key else ()

    def _http_get_json(self, path: str) -> tuple[dict[str, Any] | None, bool, str | None]:
        """Return `(json_dict, tempo_reachable, error_reason)`."""
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                body = resp.read().decode("utf-8", errors="replace")
                if not body.strip():
                    return {}, True, None
                data = json.loads(body)
                return (data if isinstance(data, dict) else {}), True, None
        except HTTPError as http_err:
            if http_err.code == 404:
                return None, True, "Trace is not yet indexed or has expired in Tempo."
            return None, True, f"Tempo returned HTTP {http_err.code}."
        except (URLError, TimeoutError, OSError):
            return None, False, "Tempo HTTP API is offline or unreachable in standalone mode."
        except json.JSONDecodeError:
            return None, True, "Tempo returned malformed JSON."

    def check_ready(self) -> bool:
        """Return True if Tempo `/ready` responds HTTP 200."""
        url = f"{self.base_url}/ready"
        req = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                return int(resp.status) == 200
        except Exception:
            return False

    def inspect_trace(
        self,
        *,
        trace_id: str | None = None,
        run_id: str | None = None,
    ) -> TraceInspectionBundle:
        """Fetch trace from Tempo by `trace_id`, falling back to `InMemoryTelemetryStore`."""
        cleaned_tid = (trace_id or "").strip().lower()
        cleaned_rid = (run_id or "").strip()
        grafana_url = self._settings.grafana_url

        tempo_nodes: list[TraceSpanNode] = []
        tempo_reachable = False
        fallback_reason: str | None = None

        if cleaned_tid and cleaned_tid != "0" * 32:
            payload, tempo_reachable, err_note = self._http_get_json(f"/api/traces/{cleaned_tid}")
            if payload:
                tempo_nodes = parse_tempo_otlp_trace(
                    payload,
                    fallback_trace_id=cleaned_tid,
                    extra_secrets=self._secrets(),
                )
            else:
                fallback_reason = err_note
        else:
            fallback_reason = "No Tempo trace ID provided; inspecting in-memory span store."

        source_backend: Literal["tempo", "in_memory", "not_found"] = "tempo"
        chosen_nodes = tempo_nodes

        if not chosen_nodes:
            mem_spans: list[RecordedSpanView] = []
            if cleaned_tid:
                mem_spans = self._store.get_spans_for_trace(cleaned_tid)
            if not mem_spans and cleaned_rid:
                mem_spans = self._store.get_spans_for_run(cleaned_rid)
                if mem_spans and not cleaned_tid:
                    cleaned_tid = mem_spans[0].trace_id

            if mem_spans:
                chosen_nodes = convert_recorded_spans(mem_spans)
                source_backend = "in_memory"
                if fallback_reason:
                    fallback_reason = f"{fallback_reason} Showing in-memory OpenTelemetry spans."
            else:
                return TraceInspectionBundle(
                    trace_id=cleaned_tid,
                    run_id=cleaned_rid,
                    source_backend="not_found",
                    tempo_reachable=tempo_reachable,
                    fallback_notice=(
                        fallback_reason or "No spans found for the requested trace or run ID."
                    ),
                    grafana_trace_url=build_grafana_exact_trace_url(grafana_url, cleaned_tid),
                    grafana_explorer_url=build_grafana_trace_explorer_url(grafana_url),
                )

        roots, waterfall, total_dur_ms = build_span_tree_and_waterfall(chosen_nodes)
        primary_root = roots[0] if roots else chosen_nodes[0]
        resolved_run_id = cleaned_rid or str(
            primary_root.attributes.get("workflow.run_id")
            or primary_root.attributes.get("chat.linked_run_id")
            or ""
        )
        resolved_tid = cleaned_tid or primary_root.trace_id
        err_cnt = sum(1 for n in chosen_nodes if n.is_error)
        slow_cnt = sum(1 for n in chosen_nodes if n.is_slow)
        overall_status = "ERROR" if err_cnt > 0 else primary_root.status
        mode_val = str(primary_root.attributes.get("research.mode") or "demo")

        return TraceInspectionBundle(
            trace_id=resolved_tid,
            run_id=resolved_run_id,
            source_backend=source_backend,
            tempo_reachable=tempo_reachable,
            fallback_notice=fallback_reason if source_backend == "in_memory" else None,
            service_name=primary_root.service_name,
            root_span_name=primary_root.name,
            mode=mode_val,
            status=overall_status,
            started_at=primary_root.started_at,
            total_duration_ms=total_dur_ms,
            span_count=len(chosen_nodes),
            error_span_count=err_cnt,
            slow_span_count=slow_cnt,
            roots=roots,
            waterfall=waterfall,
            grafana_trace_url=build_grafana_exact_trace_url(grafana_url, resolved_tid),
            grafana_explorer_url=build_grafana_trace_explorer_url(grafana_url),
        )

    def search_recent_traces(self, limit: int = 20) -> list[TraceSummaryItem]:
        """Return recent traces combining Tempo `/api/search` and `InMemoryTelemetryStore`."""
        items_by_tid: dict[str, TraceSummaryItem] = {}

        query = urllib.parse.urlencode(
            {
                "limit": max(1, min(limit, 50)),
                "q": '{resource.service.name="gemini-agriculture-research-assistant"}',
            }
        )
        payload, _reachable, _err = self._http_get_json(f"/api/search?{query}")
        if payload and isinstance(payload.get("traces"), list):
            for raw in payload["traces"]:
                if not isinstance(raw, dict):
                    continue
                tid = str(raw.get("traceID") or "").strip().lower()
                if not tid:
                    continue
                try:
                    start_ns = int(raw.get("startTimeUnixNano") or 0)
                except (TypeError, ValueError):
                    start_ns = 0
                started_iso = (
                    datetime.fromtimestamp(start_ns / 1e9, tz=UTC).isoformat()
                    if start_ns > 0
                    else ""
                )
                try:
                    dur_ms = float(raw.get("durationMs") or 0.0)
                except (TypeError, ValueError):
                    dur_ms = 0.0
                span_set = raw.get("spanSet") or {}
                matched_cnt = int(span_set.get("matched") or 0) if isinstance(span_set, dict) else 0
                items_by_tid[tid] = TraceSummaryItem(
                    trace_id=tid,
                    root_span_name=str(raw.get("rootTraceName") or "agriculture_research.workflow"),
                    started_at=started_iso,
                    duration_ms=round(dur_ms, 2),
                    span_count=matched_cnt,
                    status="OK",
                    source_backend="tempo",
                )

        for mem in self._store.list_recent_traces(limit=limit):
            tid = str(mem.get("trace_id") or "").lower()
            if not tid:
                continue
            if tid in items_by_tid:
                existing = items_by_tid[tid]
                existing.run_id = str(mem.get("run_id") or existing.run_id)
                existing.mode = str(mem.get("mode") or existing.mode)
                existing.status = str(mem.get("status") or existing.status)
                if existing.span_count == 0:
                    existing.span_count = int(mem.get("span_count") or 0)
            else:
                items_by_tid[tid] = TraceSummaryItem(
                    trace_id=tid,
                    run_id=str(mem.get("run_id") or ""),
                    root_span_name=str(mem.get("root_span_name") or ""),
                    started_at=str(mem.get("started_at") or ""),
                    duration_ms=float(mem.get("duration_ms") or 0.0),
                    span_count=int(mem.get("span_count") or 0),
                    status=str(mem.get("status") or "OK"),
                    mode=str(mem.get("mode") or "demo"),
                    source_backend="in_memory",
                )

        ordered = sorted(
            items_by_tid.values(),
            key=lambda it: it.started_at,
            reverse=True,
        )
        return ordered[:limit]
