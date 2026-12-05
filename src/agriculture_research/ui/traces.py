"""Tab 6: Traces — Tempo-backed Waterfall timeline, hierarchical Span Tree, and Span Details."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from agriculture_research.config import Settings
from agriculture_research.models import GroundedResearchResponse
from agriculture_research.tempo_client import (
    TempoClient,
    TraceSpanNode,
    build_grafana_exact_trace_url,
    build_grafana_trace_explorer_url,
)
from agriculture_research.ui.layout import render_empty_tab_state
from agriculture_research.ui.state import get_chat_history_for_run


def _render_span_tree_lines(nodes: list[TraceSpanNode], lines: list[str]) -> None:
    for node in nodes:
        indent = "  " * node.depth + ("├─ " if node.depth > 0 else "● ")
        icon = "🔴" if node.is_error else ("🟠" if node.is_slow else "🟢")
        qid = node.attributes.get("research.query_id")
        tool = node.attributes.get("adk.tool_name")
        extra = f" [{qid}]" if qid else (f" ({tool})" if tool else "")
        lines.append(
            f"{indent}{icon} {node.name}{extra}  —  {node.duration_ms:.2f} ms "
            f"[{node.status}] (span={node.span_id[:8]})"
        )
        if node.children:
            _render_span_tree_lines(node.children, lines)


def render_traces_tab(
    *,
    settings: Settings,
    selected_run: GroundedResearchResponse | None,
) -> None:
    """Render the Tempo + OpenTelemetry Trace Explorer tab."""
    tempo = TempoClient(settings=settings)
    recent_traces = tempo.search_recent_traces(limit=20)

    if selected_run is None and not recent_traces:
        render_empty_tab_state(
            "Trace & Waterfall Explorer",
            "Run a crop research workflow first to generate OpenTelemetry traces, inspect "
            "the nested stage/query/chat span tree and waterfall chart, or jump directly into "
            "Grafana Tempo.",
        )
        return

    # Build candidate trace selector options (Selected run root trace + chat traces + recent traces)
    trace_options: list[tuple[str, str, str]] = []
    seen_tids: set[str] = set()

    if selected_run is not None:
        run_tid = (selected_run.trace.trace_id or "").strip().lower()
        if run_tid:
            seen_tids.add(run_tid)
            trace_options.append(
                (
                    run_tid,
                    selected_run.trace.run_id,
                    f"Workflow Run {selected_run.trace.run_id} · {run_tid[:16]}… "
                    f"({selected_run.trace.total_duration_ms:.1f} ms)",
                )
            )
        for idx, c_msg in enumerate(get_chat_history_for_run(selected_run.trace.run_id)):
            if c_msg.role == "assistant" and c_msg.trace_id:
                ctid = c_msg.trace_id.strip().lower()
                if ctid not in seen_tids:
                    seen_tids.add(ctid)
                    trace_options.append(
                        (
                            ctid,
                            selected_run.trace.run_id,
                            f"Chat Turn #{idx // 2 + 1} ({selected_run.trace.run_id}) · "
                            f"{ctid[:16]}…",
                        )
                    )

    for rt in recent_traces:
        if rt.trace_id not in seen_tids:
            seen_tids.add(rt.trace_id)
            trace_options.append(
                (
                    rt.trace_id,
                    rt.run_id,
                    f"{rt.root_span_name} · {rt.trace_id[:16]}… "
                    f"({rt.duration_ms:.1f} ms · {rt.source_backend})",
                )
            )

    sel_c1, sel_c2, sel_c3 = st.columns([6, 2, 2])
    chosen_tid = ""
    chosen_rid = selected_run.trace.run_id if selected_run else ""
    with sel_c1:
        if trace_options:
            labels = {tid: lbl for tid, _rid, lbl in trace_options}
            rid_by_tid = {tid: rid for tid, rid, _lbl in trace_options}
            chosen_tid = st.selectbox(
                "Select Trace to Inspect",
                options=[tid for tid, _rid, _lbl in trace_options],
                format_func=lambda t: labels.get(t, t),
                key="trace_explorer_selector",
            )
            chosen_rid = rid_by_tid.get(chosen_tid, chosen_rid)

    bundle = tempo.inspect_trace(trace_id=chosen_tid or None, run_id=chosen_rid or None)
    grafana_exact = bundle.grafana_trace_url or build_grafana_exact_trace_url(
        settings.grafana_url, bundle.trace_id
    )
    grafana_dash = bundle.grafana_explorer_url or build_grafana_trace_explorer_url(
        settings.grafana_url
    )

    with sel_c2:
        st.link_button(
            "🔎 Open Exact Trace in Tempo",
            url=grafana_exact,
            width="stretch",
        )
    with sel_c3:
        st.link_button(
            "📊 Grafana Trace Explorer",
            url=grafana_dash,
            width="stretch",
        )

    if bundle.fallback_notice:
        st.info(f"ℹ️ {bundle.fallback_notice}")

    if bundle.source_backend == "not_found" or not bundle.waterfall:
        st.warning("No spans were found for the selected trace ID.")
        return

    # 1. Trace Summary Strip
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Run ID", bundle.run_id or "n/a")
    m2.metric("Source Backend", "Tempo API" if bundle.source_backend == "tempo" else "In-Memory")
    m3.metric("Total Duration", f"{bundle.total_duration_ms:.1f} ms")
    m4.metric("Span Count", bundle.span_count)
    m5.metric("Status", bundle.status)
    m6.metric("Slow / Error Spans", f"{bundle.slow_span_count} / {bundle.error_span_count}")

    st.caption(
        f"**Trace ID:** `{bundle.trace_id}` · **Root Span:** `{bundle.root_span_name}` · "
        f"**Mode:** `{bundle.mode}` · **Started:** `{bundle.started_at}`"
    )

    # 2. Waterfall / Timeline Chart (Altair Gantt)
    st.markdown("#### 1. Span Waterfall Timeline")
    wf_df = pd.DataFrame(
        [
            {
                "Order": item.order,
                "Span": item.label,
                "SpanName": item.name,
                "Stage": item.stage,
                "Start (ms)": item.start_offset_ms,
                "End (ms)": item.end_offset_ms,
                "Duration (ms)": item.duration_ms,
                "% of Trace": item.pct_of_trace,
                "Status": item.status,
                "Health": (
                    "Error"
                    if item.category == "error"
                    else ("Slow (>=1s)" if item.category == "slow" else "OK")
                ),
                "SpanID": item.span_id,
            }
            for item in bundle.waterfall
        ]
    )

    gantt = (
        alt.Chart(wf_df)
        .mark_bar(cornerRadius=3, height=18)
        .encode(
            x=alt.X("Start (ms):Q", title="Offset from Trace Start (ms)"),
            x2="End (ms):Q",
            y=alt.Y(
                "Span:N",
                sort=alt.EncodingSortField(field="Order", order="ascending"),
                title=None,
                axis=alt.Axis(labelLimit=360),
            ),
            color=alt.Color(
                "Health:N",
                scale=alt.Scale(
                    domain=["OK", "Slow (>=1s)", "Error"],
                    range=["#2d6a4f", "#d97706", "#b91c1c"],
                ),
            ),
            tooltip=[
                "SpanName:N",
                "Stage:N",
                "Start (ms):Q",
                "Duration (ms):Q",
                "% of Trace:Q",
                "Status:N",
                "SpanID:N",
            ],
        )
        .properties(height=max(210, 30 * len(bundle.waterfall)))
    )
    st.altair_chart(gantt, width="stretch")

    # 3. Span Tree + 4. Span Details Side-by-Side
    tree_col, detail_col = st.columns([5, 5])
    with tree_col:
        st.markdown("#### 2. Hierarchical Span Tree")
        tree_lines: list[str] = []
        _render_span_tree_lines(bundle.roots, tree_lines)
        st.code("\n".join(tree_lines), language="text")

    with detail_col:
        st.markdown("#### 3. Span Details Inspector")
        span_by_id = {w.span_id: w for w in bundle.waterfall}
        selected_span_id = st.selectbox(
            "Inspect Span Attributes & Events",
            options=[w.span_id for w in bundle.waterfall],
            format_func=lambda sid: (
                f"{span_by_id[sid].label} ({span_by_id[sid].duration_ms:.2f} ms)"
            ),
            key=f"span_detail_select_{bundle.trace_id}",
        )
        chosen_span = span_by_id[selected_span_id]
        with st.container(border=True):
            st.markdown(
                f"**`{chosen_span.name}`**  \n"
                f"Span ID: `{chosen_span.span_id}` · "
                f"Parent: `{chosen_span.parent_span_id or 'root'}` · "
                f"Stage: `{chosen_span.stage}` · "
                f"Status: `{chosen_span.status}` · "
                f"Start: `+{chosen_span.start_offset_ms:.2f} ms` · "
                f"Duration: `{chosen_span.duration_ms:.2f} ms` ({chosen_span.pct_of_trace}%)"
            )
            if chosen_span.error_message:
                st.error(f"Sanitized Error Type: `{chosen_span.error_message}`")

            st.markdown("**Sanitized Attributes (Secrets & Raw Prompts Redacted):**")
            if chosen_span.attributes:
                attr_rows = [
                    {"attribute": k, "value": str(v)}
                    for k, v in sorted(chosen_span.attributes.items())
                ]
                st.dataframe(attr_rows, width="stretch", hide_index=True)
            else:
                st.caption("No allowlisted attributes recorded on this span.")

            if chosen_span.events:
                st.markdown(f"**Span Events ({len(chosen_span.events)}):**")
                ev_rows = [
                    {
                        "offset_ms": ev.offset_ms,
                        "event": ev.name,
                        "timestamp": ev.timestamp_iso,
                        "attributes": ", ".join(
                            f"{k}={v}" for k, v in sorted(ev.attributes.items())
                        ),
                    }
                    for ev in chosen_span.events
                ]
                st.dataframe(ev_rows, width="stretch", hide_index=True)
