"""Tab 3: Evidence — Search, 6 filters, 4 sort modes, pagination, and CSV/JSON exports."""

from __future__ import annotations

import json
import math
import re

import streamlit as st

from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    EvidenceItem,
    GroundedResearchResponse,
    SourceRecord,
)
from agriculture_research.ui.layout import render_empty_tab_state
from agriculture_research.ui.state import (
    build_citation_mapping_rows,
    build_evidence_export_rows,
    build_sources_export_rows,
    rows_to_csv,
)

PAGE_SIZE = 10


def _extract_year_score(pub_date: str | None) -> int:
    if not pub_date:
        return 0
    m = re.search(r"\b(19|20)\d{2}\b", pub_date)
    return int(m.group(0)) if m else 0


def _build_source_claim_statuses(response: GroundedResearchResponse) -> dict[str, set[str]]:
    by_src: dict[str, set[str]] = {}
    for a in response.claim_assessments:
        for sid in [*a.supporting_source_ids, *a.conflicting_source_ids]:
            by_src.setdefault(sid, set()).add(a.status.value)
    return by_src


def _build_source_question_ids(response: GroundedResearchResponse) -> dict[str, set[str]]:
    by_src: dict[str, set[str]] = {}
    for ev in response.evidence_items:
        bucket = by_src.setdefault(ev.source_id, set())
        bucket.update(ev.question_ids)
    return by_src


def filter_and_sort_sources(
    response: GroundedResearchResponse,
    *,
    search_text: str = "",
    publisher_filter: str = "ALL",
    source_type_filter: str = "ALL",
    authority_tier_filter: str = "ALL",
    question_filter: str = "ALL",
    claim_status_filter: str = "ALL",
    geographic_filter: str = "ALL",
    sort_by: str = "authority",
) -> list[SourceRecord]:
    """Filter and sort `response.sources` across all 6 filter axes and 4 sort modes."""
    needle = search_text.strip().lower()
    src_statuses = _build_source_claim_statuses(response)
    src_questions = _build_source_question_ids(response)
    ev_by_src: dict[str, list[EvidenceItem]] = {}
    for ev in response.evidence_items:
        ev_by_src.setdefault(ev.source_id, []).append(ev)

    indexed: list[tuple[int, SourceRecord, int]] = []
    for order_idx, src in enumerate(response.sources):
        if publisher_filter != "ALL" and src.publisher != publisher_filter:
            continue
        if source_type_filter != "ALL" and src.source_type.value != source_type_filter:
            continue
        if authority_tier_filter != "ALL" and f"Tier {src.authority_tier}" != authority_tier_filter:
            continue
        if question_filter != "ALL" and question_filter not in src_questions.get(
            src.source_id, set()
        ):
            continue
        if claim_status_filter != "ALL" and claim_status_filter not in src_statuses.get(
            src.source_id, set()
        ):
            continue
        if geographic_filter != "ALL" and src.geographic_scope != geographic_filter:
            continue

        evs = ev_by_src.get(src.source_id, [])
        haystack = " ".join(
            [
                src.source_id,
                src.title,
                src.publisher,
                src.canonical_url,
                src.geographic_scope,
                " ".join(src.crop_applicability),
                " ".join(src.supporting_snippets),
                " ".join(e.extracted_fact for e in evs),
            ]
        ).lower()
        if needle and needle not in haystack:
            continue

        relevance_score = (
            haystack.count(needle) * 10 + len(evs) if needle else len(evs) * 5 - src.authority_tier
        )
        indexed.append((order_idx, src, relevance_score))

    if sort_by == "authority":
        indexed.sort(key=lambda t: (t[1].authority_tier, t[0]))
    elif sort_by == "recency":
        indexed.sort(
            key=lambda t: (-_extract_year_score(t[1].publication_date), t[1].authority_tier, t[0])
        )
    elif sort_by == "relevance":
        indexed.sort(key=lambda t: (-t[2], t[1].authority_tier, t[0]))
    else:  # retrieval_order
        indexed.sort(key=lambda t: t[0])

    return [t[1] for t in indexed]


def paginate_items(
    items: list[SourceRecord], page: int, page_size: int = PAGE_SIZE
) -> tuple[list[SourceRecord], int, int]:
    """Return `(page_slice, clamped_page_1_indexed, total_pages)`."""
    total_pages = max(1, math.ceil(len(items) / max(1, page_size)))
    clamped = max(1, min(page, total_pages))
    start = (clamped - 1) * page_size
    end = start + page_size
    return items[start:end], clamped, total_pages


def render_evidence_tab(selected_run: GroundedResearchResponse | None) -> None:
    """Render the Evidence & Citations Explorer with filters, sorting, pagination, and exports."""
    if selected_run is None:
        render_empty_tab_state(
            "Evidence & Citations Explorer",
            "Complete a research run to search, filter, sort, and export normalized sources, "
            "retrieved evidence passages, and claim-to-citation provenance mappings.",
        )
        return

    publishers = sorted({s.publisher for s in selected_run.sources})
    src_types = sorted({s.source_type.value for s in selected_run.sources})
    tiers = [f"Tier {t}" for t in sorted({s.authority_tier for s in selected_run.sources})]
    rqs = [rq.question_id for rq in selected_run.research_questions]
    geos = sorted({s.geographic_scope for s in selected_run.sources})

    # Search + Sort Row
    s_col1, s_col2 = st.columns([7, 3])
    with s_col1:
        search_txt = st.text_input(
            "Search Sources & Supporting Passages",
            placeholder="Search by crop, soil, publisher, snippet, URL, or SRC ID…",
            key="evidence_search_input",
        )
    with s_col2:
        sort_choice = st.selectbox(
            "Sort Sources By",
            options=["authority", "recency", "relevance", "retrieval_order"],
            format_func=lambda s: {
                "authority": "Authority Tier (Best First)",
                "recency": "Publication Recency (Newest First)",
                "relevance": "Evidence Density / Keyword Relevance",
                "retrieval_order": "Original Retrieval Order",
            }[s],
            key="evidence_sort_select",
        )

    # 6 Compact Filter Controls
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    with f1:
        pub_f = st.selectbox("Publisher", ["ALL", *publishers], key="ev_f_pub")
    with f2:
        type_f = st.selectbox("Source Type", ["ALL", *src_types], key="ev_f_type")
    with f3:
        tier_f = st.selectbox("Authority Tier", ["ALL", *tiers], key="ev_f_tier")
    with f4:
        rq_f = st.selectbox("Question", ["ALL", *rqs], key="ev_f_rq")
    with f5:
        status_f = st.selectbox(
            "Claim Status",
            ["ALL", "SUPPORTED", "PARTIALLY_SUPPORTED", "CONFLICTING", "UNKNOWN"],
            key="ev_f_status",
        )
    with f6:
        geo_f = st.selectbox("Geo Scope", ["ALL", *geos], key="ev_f_geo")

    filtered_sources = filter_and_sort_sources(
        selected_run,
        search_text=search_txt,
        publisher_filter=pub_f,
        source_type_filter=type_f,
        authority_tier_filter=tier_f,
        question_filter=rq_f,
        claim_status_filter=status_f,
        geographic_filter=geo_f,
        sort_by=sort_choice,
    )

    page_key = f"evidence_page_{selected_run.trace.run_id}"
    cur_page = int(st.session_state.get(page_key, 1))
    page_items, cur_page, total_pages = paginate_items(filtered_sources, cur_page, PAGE_SIZE)
    st.session_state[page_key] = cur_page

    nav1, nav2, nav3 = st.columns([6, 2, 2])
    with nav1:
        st.caption(
            f"Showing **{len(page_items)}** of **{len(filtered_sources)}** matching sources "
            f"(Total deduplicated in run: **{len(selected_run.sources)}** · "
            f"Page {cur_page}/{total_pages})"
        )
    with nav2:
        if st.button(
            "◀ Prev Page",
            disabled=cur_page <= 1,
            width="stretch",
            key="ev_prev_btn",
        ):
            st.session_state[page_key] = max(1, cur_page - 1)
            st.rerun()
    with nav3:
        if st.button(
            "Next Page ▶",
            disabled=cur_page >= total_pages,
            width="stretch",
            key="ev_next_btn",
        ):
            st.session_state[page_key] = min(total_pages, cur_page + 1)
            st.rerun()

    ev_by_src: dict[str, list[EvidenceItem]] = {}
    for ev in selected_run.evidence_items:
        ev_by_src.setdefault(ev.source_id, []).append(ev)

    claims_by_src: dict[str, list[str]] = {}
    for a in selected_run.claim_assessments:
        for sid in a.supporting_source_ids:
            claims_by_src.setdefault(sid, []).append(f"{a.claim_id} ({a.status.value})")
        for sid in a.conflicting_source_ids:
            claims_by_src.setdefault(sid, []).append(f"{a.claim_id} (CONFLICTS)")

    if not page_items:
        st.info("No sources match the active search and filter selections.")
    for src in page_items:
        type_lbl = SOURCE_TYPE_LABELS[src.source_type]
        pub_dt = src.publication_date or "Unspecified"
        linked_evs = ev_by_src.get(src.source_id, [])
        linked_claims = claims_by_src.get(src.source_id, [])
        crop_tags = ", ".join(src.crop_applicability) if src.crop_applicability else "General"
        dup_note = f" · Merged {src.duplicate_count} hits" if src.duplicate_count > 1 else ""

        with st.container(border=True):
            st.markdown(
                f"##### `[{src.source_id}]` [{src.title}]({src.canonical_url})  \n"
                f"**{src.publisher}** · `{type_lbl}` (**Tier {src.authority_tier}**) · "
                f"Published: `{pub_dt}` · Retrieved: `{src.retrieval_date}` · "
                f"Scope: `{src.geographic_scope}` · Crop: `{crop_tags}`{dup_note}"
            )
            if src.supporting_snippets:
                st.markdown(f'> *"{src.supporting_snippets[0]}"*')
            if linked_claims:
                st.caption("Linked claim verifications: " + ", ".join(linked_claims))

            if linked_evs:
                with st.expander(
                    f"Supporting Evidence Items ({len(linked_evs)}) — "
                    "Retrieved Passage vs. Model Interpretation",
                    expanded=False,
                ):
                    for ev in linked_evs:
                        st.markdown(
                            f"**`{ev.evidence_id}`** · Stance: `{ev.stance}` · "
                            f"Questions: `{', '.join(ev.question_ids)}` · "
                            f"Queries: `{', '.join(ev.query_ids)}`"
                        )
                        st.markdown(f"- **Retrieved Evidence Fact:** {ev.extracted_fact}")
                        if ev.direct_snippet and ev.direct_snippet != ev.extracted_fact:
                            st.markdown(f'- **Direct Source Passage:** *"{ev.direct_snippet}"*')
                        if ev.model_interpretation:
                            st.info(
                                f"**Model Interpretation (Separated):** {ev.model_interpretation}"
                            )
                        else:
                            st.caption(
                                "Model Interpretation: None (direct source-attributed fact)."
                            )

    # Downloads Row (Sources, Evidence Items, Citation Mapping in CSV and JSON)
    with st.expander("⬇ Download Sources, Evidence Items & Citation Mapping (CSV / JSON)"):
        src_rows = build_sources_export_rows(selected_run)
        ev_rows = build_evidence_export_rows(selected_run)
        cit_rows = build_citation_mapping_rows(selected_run)
        rid = selected_run.trace.run_id

        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Normalized Sources**")
            st.download_button(
                "Sources CSV",
                data=rows_to_csv(src_rows),
                file_name=f"{rid}_sources.csv",
                mime="text/csv",
                width="stretch",
                key=f"dl_src_csv_{rid}",
            )
            st.download_button(
                "Sources JSON",
                data=json.dumps(src_rows, indent=2, ensure_ascii=False),
                file_name=f"{rid}_sources.json",
                mime="application/json",
                width="stretch",
                key=f"dl_src_json_{rid}",
            )
        with d2:
            st.markdown("**Evidence Items**")
            st.download_button(
                "Evidence CSV",
                data=rows_to_csv(ev_rows),
                file_name=f"{rid}_evidence.csv",
                mime="text/csv",
                width="stretch",
                key=f"dl_ev_csv_{rid}",
            )
            st.download_button(
                "Evidence JSON",
                data=json.dumps(ev_rows, indent=2, ensure_ascii=False),
                file_name=f"{rid}_evidence.json",
                mime="application/json",
                width="stretch",
                key=f"dl_ev_json_{rid}",
            )
        with d3:
            st.markdown("**Claim-to-Citation Mapping**")
            st.download_button(
                "Citation Mapping CSV",
                data=rows_to_csv(cit_rows),
                file_name=f"{rid}_citation_mapping.csv",
                mime="text/csv",
                width="stretch",
                key=f"dl_cit_csv_{rid}",
            )
            st.download_button(
                "Citation Mapping JSON",
                data=json.dumps(cit_rows, indent=2, ensure_ascii=False),
                file_name=f"{rid}_citation_mapping.json",
                mime="application/json",
                width="stretch",
                key=f"dl_cit_json_{rid}",
            )
