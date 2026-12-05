"""Tab 2: Query Fan-Out — Dedicated Journey view and searchable/filterable Table view."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from agriculture_research.models import (
    GroundedResearchResponse,
    QueryExecutionRecord,
    StepStatus,
    compute_run_kpis,
)
from agriculture_research.ui.layout import render_empty_tab_state
from agriculture_research.ui.state import rows_to_csv


def synthesize_fanout_records(
    response: GroundedResearchResponse,
) -> list[QueryExecutionRecord]:
    """Return `response.query_executions`, synthesizing records if inspecting legacy runs."""
    if response.query_executions:
        return list(response.query_executions)

    rq_map = {rq.question_id: rq.question for rq in response.research_questions}
    q_to_sids: dict[str, list[str]] = {}
    for ev in response.evidence_items:
        for qid in ev.query_ids:
            bucket = q_to_sids.setdefault(qid, [])
            if ev.source_id not in bucket:
                bucket.append(ev.source_id)

    synthesized: list[QueryExecutionRecord] = []
    for sq in response.search_queries:
        sids = q_to_sids.get(sq.query_id, [])
        synthesized.append(
            QueryExecutionRecord(
                query_id=sq.query_id,
                question_id=sq.question_id,
                research_question=rq_map.get(sq.question_id, ""),
                query=sq.query,
                status=StepStatus.COMPLETED,
                source_count=len(sids),
                deduplicated_source_ids=sids,
                executed_web_queries=[sq.query],
                latency_ms=0.0,
                model_used=response.model_used,
                grounding_status="grounded" if response.mode_used == "live" else "fixture",
            )
        )
    return synthesized


def filter_fanout_records(
    records: list[QueryExecutionRecord],
    *,
    search_text: str = "",
    question_filter: str = "ALL",
    status_filter: str = "ALL",
) -> list[QueryExecutionRecord]:
    """Filter query fan-out execution records by keyword, research question ID, and status."""
    needle = search_text.strip().lower()
    out: list[QueryExecutionRecord] = []
    for rec in records:
        if question_filter != "ALL" and rec.question_id != question_filter:
            continue
        if status_filter != "ALL" and rec.status.value != status_filter.lower():
            continue
        if needle:
            hay = " ".join(
                [
                    rec.query_id,
                    rec.question_id,
                    rec.research_question,
                    rec.query,
                    " ".join(rec.executed_web_queries),
                    " ".join(rec.deduplicated_source_ids),
                    rec.model_used,
                    rec.grounding_status,
                ]
            ).lower()
            if needle not in hay:
                continue
        out.append(rec)
    return out


def build_fanout_table_rows(records: list[QueryExecutionRecord]) -> list[dict[str, Any]]:
    """Build flat rows for the Query Fan-Out Table view and CSV export."""
    return [
        {
            "query_id": r.query_id,
            "question_id": r.question_id,
            "research_question": r.research_question,
            "generated_query": r.query,
            "status": r.status.value,
            "grounding_status": r.grounding_status,
            "sources_returned": r.source_count,
            "deduplicated_sources": ", ".join(r.deduplicated_source_ids) or "None",
            "latency_ms": round(r.latency_ms, 1),
            "model_used": r.model_used,
            "executed_web_queries": "; ".join(r.executed_web_queries),
        }
        for r in records
    ]


def render_fanout_tab(selected_run: GroundedResearchResponse | None) -> None:
    """Render the dedicated Query Fan-Out Explorer with Journey and Table views."""
    if selected_run is None:
        render_empty_tab_state(
            "Query Fan-Out Explorer",
            "Run a crop research query first to inspect how your prompt decomposes into "
            "targeted sub-questions, search queries, grounded source hits, and verified claims.",
        )
        return

    kpis = compute_run_kpis(selected_run)
    records = synthesize_fanout_records(selected_run)
    src_map = {s.source_id: s for s in selected_run.sources}
    esc = html.escape

    # Pipeline Journey Strip (No horizontal overflow)
    flow_html = f"""
    <div class="agri-journey-flow">
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">1 · User Question</div>
        <div class="agri-journey-node-val">1 Prompt</div>
      </div>
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">2 · Sub-Questions</div>
        <div class="agri-journey-node-val">{kpis.research_questions} Questions</div>
      </div>
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">3 · Search Fan-Out</div>
        <div class="agri-journey-node-val">{kpis.search_queries} Queries</div>
      </div>
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">4 · Raw Grounding</div>
        <div class="agri-journey-node-val">{kpis.sources_retrieved} Hits</div>
      </div>
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">5 · Deduplicated</div>
        <div class="agri-journey-node-val">{kpis.sources_deduplicated} Sources</div>
      </div>
      <div class="agri-journey-node">
        <div class="agri-journey-node-label">6 · Evidence & Claims</div>
        <div class="agri-journey-node-val">
          {kpis.evidence_items} Ev · {kpis.claims_total} Claims
        </div>
      </div>
    </div>
    """
    st.markdown(flow_html, unsafe_allow_html=True)

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([3, 3, 2, 2])
    with ctrl1:
        view_mode = st.radio(
            "Fan-Out View Mode",
            options=["Journey view", "Table view"],
            horizontal=True,
            key="fanout_view_mode_radio",
        )
    with ctrl2:
        search_txt = st.text_input(
            "Filter Queries",
            placeholder="Search query text, domain, source ID…",
            key="fanout_search_input",
        )
    with ctrl3:
        rq_options = ["ALL", *[rq.question_id for rq in selected_run.research_questions]]
        q_filter = st.selectbox(
            "Research Question",
            options=rq_options,
            key="fanout_rq_filter",
        )
    with ctrl4:
        st_filter = st.selectbox(
            "Execution Status",
            options=["ALL", "completed", "degraded", "failed"],
            key="fanout_status_filter",
        )

    filtered = filter_fanout_records(
        records,
        search_text=search_txt,
        question_filter=q_filter,
        status_filter=st_filter,
    )

    if view_mode == "Journey view":
        if filtered:
            chart_df = pd.DataFrame(
                [
                    {
                        "Query": f"{r.query_id} ({r.question_id})",
                        "Raw Sources": r.source_count,
                        "Unique Sources": len(r.deduplicated_source_ids),
                        "Latency (ms)": round(r.latency_ms, 1),
                        "Status": r.status.value.upper(),
                    }
                    for r in filtered
                ]
            )
            bar_chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("Raw Sources:Q", title="Retrieved Source Hits"),
                    y=alt.Y("Query:N", sort=None, title="Fan-Out Query"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["COMPLETED", "DEGRADED", "FAILED"],
                            range=["#2d6a4f", "#b45309", "#b91c1c"],
                        ),
                    ),
                    tooltip=[
                        "Query:N",
                        "Raw Sources:Q",
                        "Unique Sources:Q",
                        "Latency (ms):Q",
                        "Status:N",
                    ],
                )
                .properties(height=max(145, 38 * len(filtered)))
            )
            st.altair_chart(bar_chart, width="stretch")

        # Group queries under their parent ResearchQuestion
        by_rq: dict[str, list[QueryExecutionRecord]] = {}
        for rec in filtered:
            by_rq.setdefault(rec.question_id, []).append(rec)

        rq_lookup = {rq.question_id: rq for rq in selected_run.research_questions}
        if not by_rq:
            st.info("No search queries match the current filter criteria.")
        for qid, q_records in by_rq.items():
            rq_obj = rq_lookup.get(qid)
            rq_heading = (
                f"{qid} · {rq_obj.focus_area.replace('_', ' ').title()} — {rq_obj.question}"
                if rq_obj
                else qid
            )
            with st.container(border=True):
                st.markdown(f"##### 🎯 {esc(rq_heading)}")
                if rq_obj and rq_obj.rationale:
                    st.caption(f"Planner rationale: {rq_obj.rationale}")

                for rec in q_records:
                    badge_icon = (
                        "🟢"
                        if rec.status == StepStatus.COMPLETED
                        else ("🟡" if rec.status == StepStatus.DEGRADED else "🔴")
                    )
                    st.markdown(
                        f"**{badge_icon} `{rec.query_id}`** · `{rec.query}`  \n"
                        f"<small>Status: `{rec.status.value}` · Grounding: "
                        f"`{rec.grounding_status}` · Raw hits: **{rec.source_count}** · "
                        f"Deduplicated: **{len(rec.deduplicated_source_ids)}** · "
                        f"Latency: `{rec.latency_ms:.1f} ms` · Model: `{rec.model_used}`</small>",
                        unsafe_allow_html=True,
                    )
                    if rec.executed_web_queries:
                        with st.expander(
                            f"Executed Google Search steps ({len(rec.executed_web_queries)}) & "
                            f"Linked Sources ({len(rec.deduplicated_source_ids)})",
                            expanded=False,
                        ):
                            st.caption(
                                "Executed web queries: "
                                + " | ".join(f"`{q}`" for q in rec.executed_web_queries)
                            )
                            for sid in rec.deduplicated_source_ids:
                                s_obj = src_map.get(sid)
                                if s_obj:
                                    st.markdown(
                                        f"- **[{s_obj.source_id}]** "
                                        f"[{s_obj.title}]({s_obj.canonical_url}) — "
                                        f"*{s_obj.publisher}* (Tier {s_obj.authority_tier})"
                                    )
                    elif rec.deduplicated_source_ids:
                        with st.expander(
                            f"Linked Deduplicated Sources ({len(rec.deduplicated_source_ids)})",
                            expanded=False,
                        ):
                            for sid in rec.deduplicated_source_ids:
                                s_obj = src_map.get(sid)
                                if s_obj:
                                    st.markdown(
                                        f"- **[{s_obj.source_id}]** "
                                        f"[{s_obj.title}]({s_obj.canonical_url}) — "
                                        f"*{s_obj.publisher}* (Tier {s_obj.authority_tier})"
                                    )
                    if rec.error:
                        st.error(f"Query error: {rec.error}")
                    if rec.warning:
                        st.warning(rec.warning)
    else:
        rows = build_fanout_table_rows(filtered)
        st.dataframe(rows, width="stretch", hide_index=True)
        st.download_button(
            "⬇ Download Query Fan-Out CSV",
            data=rows_to_csv(rows),
            file_name=f"{selected_run.trace.run_id}_query_fanout.csv",
            mime="text/csv",
            key=f"dl_fanout_csv_{selected_run.trace.run_id}",
        )
