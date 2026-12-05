"""Tab 4: Verification — Separate KPI cards, status distribution chart, and claim inspector."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from agriculture_research.models import (
    ClaimAssessment,
    GroundedResearchResponse,
    VerificationStatus,
    compute_run_kpis,
)
from agriculture_research.ui.layout import render_empty_tab_state
from agriculture_research.ui.state import rows_to_csv

STATUS_ICONS: dict[VerificationStatus, str] = {
    VerificationStatus.SUPPORTED: "🟢 SUPPORTED",
    VerificationStatus.PARTIALLY_SUPPORTED: "🟡 PARTIALLY_SUPPORTED",
    VerificationStatus.CONFLICTING: "🟠 CONFLICTING",
    VerificationStatus.UNKNOWN: "⚪ UNKNOWN",
}


def filter_claim_assessments(
    assessments: list[ClaimAssessment],
    *,
    status_filter: str = "ALL",
    search_text: str = "",
) -> list[ClaimAssessment]:
    """Filter `ClaimAssessment` items by verification status/suppression and keyword."""
    needle = search_text.strip().lower()
    out: list[ClaimAssessment] = []
    for a in assessments:
        if status_filter == "SUPPRESSED":
            is_sup = a.is_safety_suppressed or (
                not a.allow_as_established_finding and a.status != VerificationStatus.CONFLICTING
            )
            if not is_sup:
                continue
        elif status_filter != "ALL" and a.status.value != status_filter:
            continue

        if needle:
            hay = " ".join(
                [
                    a.claim_id,
                    a.claim_statement,
                    a.category.value,
                    a.exact_support_rationale,
                    a.conflict_note or "",
                    a.missing_evidence_note or "",
                    a.suppression_reason or "",
                    " ".join(a.supporting_source_ids),
                    " ".join(a.conflicting_source_ids),
                ]
            ).lower()
            if needle not in hay:
                continue
        out.append(a)
    return out


def build_verification_compact_rows(
    assessments: list[ClaimAssessment],
) -> list[dict[str, Any]]:
    """Build compact scannable rows for the deterministic verification table."""
    rows: list[dict[str, Any]] = []
    for a in assessments:
        is_sup = a.is_safety_suppressed or (
            not a.allow_as_established_finding and a.status != VerificationStatus.CONFLICTING
        )
        rows.append(
            {
                "claim_id": a.claim_id,
                "status": STATUS_ICONS.get(a.status, a.status.value),
                "established": "Yes" if a.allow_as_established_finding else "Suppressed",
                "claim_statement": a.claim_statement,
                "supporting_sources": ", ".join(a.supporting_source_ids) or "None",
                "conflicting_sources": ", ".join(a.conflicting_source_ids) or "None",
                "best_tier": f"Tier {a.authority_tier_best}" if a.authority_tier_best else "N/A",
                "alignment": round(a.alignment_score, 2),
                "safety_suppressed": "Yes" if is_sup else "No",
            }
        )
    return rows


def render_verification_tab(selected_run: GroundedResearchResponse | None) -> None:
    """Render the Deterministic Claim Verification tab with separate KPI counts and chart."""
    if selected_run is None:
        render_empty_tab_state(
            "Deterministic Claim Verification",
            "Run a crop research query first to inspect separate Supported, Partially supported, "
            "Conflicting, Unknown, and Suppressed claim counts and per-claim verification rules.",
        )
        return

    kpis = compute_run_kpis(selected_run)

    # 5 Unambiguous, Separate Verification KPI Cards (Replaces old 'Supported / Partial')
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Supported", kpis.supported_claims)
    k2.metric("Partially Supported", kpis.partially_supported_claims)
    k3.metric("Conflicting", kpis.conflicting_claims)
    k4.metric("Unknown", kpis.unknown_claims)
    k5.metric("Suppressed", kpis.suppressed_unsafe_claims)

    status_sum = (
        kpis.supported_claims
        + kpis.partially_supported_claims
        + kpis.conflicting_claims
        + kpis.unknown_claims
    )
    st.caption(
        f"Total candidate claims evaluated: **{kpis.claims_total}** · "
        "`Supported` + `Partially Supported` + `Conflicting` + `Unknown` = "
        f"**{status_sum}**. "
        "`Suppressed` tracks claims withheld from established findings due to missing evidence, "
        "non-institutional single sources, or prescription safety rules."
    )

    # Status Distribution Chart
    dist_df = pd.DataFrame(
        [
            {"Status": "Supported", "Count": kpis.supported_claims},
            {"Status": "Partially supported", "Count": kpis.partially_supported_claims},
            {"Status": "Conflicting", "Count": kpis.conflicting_claims},
            {"Status": "Unknown", "Count": kpis.unknown_claims},
            {"Status": "Suppressed", "Count": kpis.suppressed_unsafe_claims},
        ]
    )
    chart = (
        alt.Chart(dist_df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            x=alt.X("Count:Q", title="Claim Count"),
            y=alt.Y(
                "Status:N",
                sort=[
                    "Supported",
                    "Partially supported",
                    "Conflicting",
                    "Unknown",
                    "Suppressed",
                ],
                title=None,
            ),
            color=alt.Color(
                "Status:N",
                legend=None,
                scale=alt.Scale(
                    domain=[
                        "Supported",
                        "Partially supported",
                        "Conflicting",
                        "Unknown",
                        "Suppressed",
                    ],
                    range=["#2d6a4f", "#ca8a04", "#d97706", "#64748b", "#b91c1c"],
                ),
            ),
            tooltip=["Status:N", "Count:Q"],
        )
        .properties(height=165)
    )
    st.altair_chart(chart, width="stretch")

    # Filter & Search Controls
    fc1, fc2, fc3 = st.columns([3, 5, 2])
    with fc1:
        status_f = st.selectbox(
            "Filter by Verification Status",
            options=[
                "ALL",
                "SUPPORTED",
                "PARTIALLY_SUPPORTED",
                "CONFLICTING",
                "UNKNOWN",
                "SUPPRESSED",
            ],
            key="ver_status_filter",
        )
    with fc2:
        search_q = st.text_input(
            "Search Claims & Rationales",
            placeholder="Filter by claim text, CLM ID, SRC ID, or rationale…",
            key="ver_search_input",
        )
    filtered = filter_claim_assessments(
        selected_run.claim_assessments,
        status_filter=status_f,
        search_text=search_q,
    )
    compact_rows = build_verification_compact_rows(filtered)
    with fc3:
        st.write("")
        st.download_button(
            "⬇ Export CSV",
            data=rows_to_csv(compact_rows),
            file_name=f"{selected_run.trace.run_id}_verification.csv",
            mime="text/csv",
            width="stretch",
            key=f"dl_ver_csv_{selected_run.trace.run_id}",
        )

    st.dataframe(compact_rows, width="stretch", hide_index=True)

    # Expandable Per-Claim Inspector
    src_map = {s.source_id: s for s in selected_run.sources}
    st.markdown(f"##### Detailed Claim Rationales ({len(filtered)} shown)")
    for a in filtered:
        badge = STATUS_ICONS.get(a.status, a.status.value)
        sup_tag = " · 🛡️ SUPPRESSED" if a.is_safety_suppressed else ""
        header = (
            f"{badge}{sup_tag} · {a.claim_id} — "
            f"{a.claim_statement[:92]}{'…' if len(a.claim_statement) > 92 else ''}"
        )
        with st.expander(header, expanded=False):
            st.markdown(f"**Full Claim:** {a.claim_statement}")
            m1, m2, m3, m4 = st.columns(4)
            m1.caption(f"**Category:** `{a.category.value}`")
            m2.caption(f"**Alignment Score:** `{a.alignment_score:.2f}`")
            m3.caption(f"**Recency:** {a.recency_assessment}")
            m4.caption(f"**Crop/Stage:** {a.crop_stage_relevance}")

            st.markdown(f"- **Authority Assessment:** {a.authority_assessment}")
            st.markdown(f"- **Support Rationale:** {a.exact_support_rationale}")
            if a.conflict_note:
                st.warning(f"**Conflict Note:** {a.conflict_note}")
            if a.missing_evidence_note:
                st.info(f"**Missing Evidence Note:** {a.missing_evidence_note}")
            if a.suppression_reason:
                st.error(f"**Safety / Suppression Reason:** {a.suppression_reason}")

            if a.supporting_source_ids:
                st.markdown("**Supporting Citations:**")
                for sid in a.supporting_source_ids:
                    s = src_map.get(sid)
                    if s:
                        st.markdown(
                            f"- **[{sid}]** [{s.title}]({s.canonical_url}) "
                            f"(*{s.publisher}*, Tier {s.authority_tier})"
                        )
            if a.conflicting_source_ids:
                st.markdown("**Conflicting / Qualifying Citations:**")
                for sid in a.conflicting_source_ids:
                    s = src_map.get(sid)
                    if s:
                        st.markdown(
                            f"- **[{sid}]** [{s.title}]({s.canonical_url}) "
                            f"(*{s.publisher}*, Tier {s.authority_tier})"
                        )
