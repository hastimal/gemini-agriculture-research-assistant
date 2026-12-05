"""Evidence Aggregator: source normalization, duplicate detection, and provenance tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from agriculture_research.models import (
    ClaimCategory,
    EvidenceItem,
    ResearchClaim,
    ResearchQuestion,
    SourceRecord,
)
from agriculture_research.retrieval import (
    QueryRetrievalOutcome,
    RawRetrievedFinding,
    canonicalize_url,
    classify_agricultural_source,
)

_PRESCRIPTION_DOSAGE_REGEX = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:lb/acre|lbs/acre|kg/ha|oz/acre|ml/l|ppm|gal/acre|liters/ha)"
    r"|apply\s+\d+|spray\s+every\s+\d+\s+days|pesticide\s+dosage|fungicide\s+rate|herbicide\s+rate)\b",
    re.IGNORECASE,
)

_FIXED_SCHEDULE_REGEX = re.compile(
    r"\b(?:water\s+exact(?:ly)?\s+every\s+\d+\s+(?:days|hours)|irrigate\s+for\s+exact(?:ly)?\s+\d+\s+minutes\s+daily"
    r"|fixed\s+\d+[- ]day\s+schedule\s+without\s+soil\s+monitoring)\b",
    re.IGNORECASE,
)


def normalize_title_fingerprint(publisher: str, title: str) -> str:
    """Create a normalized fingerprint to detect mirror URLs repeating the same underlying
    publication.
    """
    clean_title = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    clean_pub = re.sub(r"[^a-z0-9]+", " ", publisher.lower()).strip()
    if len(clean_title) < 12:
        return ""
    return f"{clean_pub}::{clean_title}"


def parse_publication_year(pub_date: str | None) -> int | None:
    """Extract a 4-digit publication year from an ISO or free-text date string if present."""
    if not pub_date:
        return None
    match = re.search(r"\b(19\d{2}|20\d{2})\b", pub_date)
    if not match:
        return None
    year = int(match.group(1))
    current_year = date.today().year
    if 1950 <= year <= current_year + 1:
        return year
    return None


def classify_claim_category(text: str) -> tuple[ClaimCategory, bool]:
    """Classify claim domain and detect high-stakes dosage or rigid schedule prescriptions."""
    lowered = text.lower()
    if _PRESCRIPTION_DOSAGE_REGEX.search(text):
        return ClaimCategory.DOSAGE_OR_CHEMICAL, True
    if _FIXED_SCHEDULE_REGEX.search(text):
        return ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION, True
    if any(
        w in lowered
        for w in ("pesticide", "fungicide", "insecticide", "herbicide", "chemical dosage")
    ):
        return ClaimCategory.DOSAGE_OR_CHEMICAL, True
    if any(
        w in lowered
        for w in ("clay", "infiltration", "hypoxia", "waterlogging", "ponding", "matric", "soil")
    ):
        return ClaimCategory.SOIL_WATER_DYNAMICS, False
    if any(
        w in lowered
        for w in (
            "flowering",
            "fruit set",
            "blossom-end rot",
            "cracking",
            "brix",
            "soluble solids",
            "ripening",
        )
    ):
        return ClaimCategory.PHYSIOLOGICAL_RESPONSE, False
    if any(
        w in lowered
        for w in ("evapotranspiration", "sensor", "tensiometer", "local", "uniformity", "salinity")
    ):
        return ClaimCategory.LOCAL_DIAGNOSTICS, False
    if any(w in lowered for w in ("deficit irrigation", "drip", "irrigation", "pulse", "moisture")):
        return ClaimCategory.IRRIGATION_STRATEGY, False
    return ClaimCategory.GENERAL_AGRONOMY, False


@dataclass
class AggregatedEvidenceBundle:
    """Output of EvidenceAggregator holding deduplicated sources, evidence items, and claims."""

    sources: list[SourceRecord] = field(default_factory=list)
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    claims: list[ResearchClaim] = field(default_factory=list)
    executed_web_queries: list[str] = field(default_factory=list)
    query_to_source_ids: dict[str, list[str]] = field(default_factory=dict)
    duplicate_merges: int = 0
    warnings: list[str] = field(default_factory=list)


def aggregate_evidence(
    outcomes: list[QueryRetrievalOutcome],
    questions: list[ResearchQuestion],
    explicit_claims: list[ResearchClaim] | None = None,
) -> AggregatedEvidenceBundle:
    """Normalize and deduplicate retrieved sources, link provenance, and assemble claims."""
    executed_queries: list[str] = []
    warnings: list[str] = []

    url_to_key: dict[str, str] = {}
    title_fp_to_key: dict[str, str] = {}
    merged_sources_by_key: dict[str, SourceRecord] = {}
    duplicate_merges = 0

    def register_or_merge_source(candidate: SourceRecord, query_id: str) -> str:
        nonlocal duplicate_merges
        canon = canonicalize_url(candidate.canonical_url)
        if not canon:
            return ""
        fp = normalize_title_fingerprint(candidate.publisher, candidate.title)

        existing_key = url_to_key.get(canon) or (title_fp_to_key.get(fp) if fp else None)
        if existing_key is not None:
            existing = merged_sources_by_key[existing_key]
            duplicate_merges += 1
            raw_urls = list(existing.raw_urls)
            for u in candidate.raw_urls or [candidate.canonical_url]:
                if u and u not in raw_urls:
                    raw_urls.append(u)
            if canon not in raw_urls and canon != existing.canonical_url:
                raw_urls.append(canon)

            snippets = list(existing.supporting_snippets)
            for snip in candidate.supporting_snippets:
                if snip and snip not in snippets:
                    snippets.append(snip)

            crops = list(existing.crop_applicability)
            for c in candidate.crop_applicability:
                if c and c not in crops:
                    crops.append(c)

            gm = dict(existing.grounding_metadata)
            matched_q = list(gm.get("matched_query_ids", []))
            if query_id and query_id not in matched_q:
                matched_q.append(query_id)
            gm["matched_query_ids"] = matched_q

            pub_date = existing.publication_date or candidate.publication_date
            geo = (
                existing.geographic_scope
                if existing.geographic_scope != "General / Unspecified"
                else candidate.geographic_scope
            )

            merged_sources_by_key[existing_key] = existing.model_copy(
                update={
                    "raw_urls": raw_urls,
                    "supporting_snippets": snippets,
                    "crop_applicability": crops,
                    "publication_date": pub_date,
                    "geographic_scope": geo,
                    "grounding_metadata": gm,
                    "duplicate_count": existing.duplicate_count + 1,
                }
            )
            url_to_key[canon] = existing_key
            if fp:
                title_fp_to_key[fp] = existing_key
            return existing_key

        key = canon
        gm = dict(candidate.grounding_metadata)
        gm["matched_query_ids"] = [query_id] if query_id else []
        normalized = candidate.model_copy(
            update={
                "canonical_url": canon,
                "raw_urls": list(dict.fromkeys(candidate.raw_urls or [canon])),
                "grounding_metadata": gm,
                "duplicate_count": 1,
            }
        )
        merged_sources_by_key[key] = normalized
        url_to_key[canon] = key
        if fp:
            title_fp_to_key[fp] = key
        return key

    pending_findings: list[tuple[str, str, str, RawRetrievedFinding]] = []

    for outcome in outcomes:
        for eq in outcome.executed_web_queries:
            if eq not in executed_queries:
                executed_queries.append(eq)
        if outcome.error:
            warnings.append(f"Retrieval failed for {outcome.query.query_id}: {outcome.error}")
            continue
        if outcome.warning:
            warnings.append(outcome.warning)

        for src in outcome.sources:
            register_or_merge_source(src, outcome.query.query_id)

        for finding in outcome.findings:
            if not finding.source_url.strip():
                continue
            canon_f = canonicalize_url(finding.source_url)
            if not canon_f:
                continue
            if canon_f not in url_to_key:
                stype, tier, pub = classify_agricultural_source(
                    canon_f,
                    finding.source_title,
                    finding.publisher_hint,
                )
                adhoc_src = SourceRecord(
                    source_id="TEMP",
                    title=finding.source_title or canon_f,
                    canonical_url=canon_f,
                    raw_urls=[finding.source_url],
                    publisher=pub,
                    source_type=stype,
                    authority_tier=tier,
                    publication_date=finding.publication_date,
                    geographic_scope=finding.geographic_scope,
                    crop_applicability=list(finding.crop_applicability),
                    supporting_snippets=[finding.direct_snippet] if finding.direct_snippet else [],
                )
                src_key = register_or_merge_source(adhoc_src, outcome.query.query_id)
            else:
                src_key = url_to_key[canon_f]
                if finding.publication_date and not merged_sources_by_key[src_key].publication_date:
                    merged_sources_by_key[src_key] = merged_sources_by_key[src_key].model_copy(
                        update={"publication_date": finding.publication_date}
                    )
            pending_findings.append(
                (
                    src_key,
                    outcome.query.question_id,
                    outcome.query.query_id,
                    finding,
                )
            )

    sorted_keys = sorted(
        merged_sources_by_key.keys(),
        key=lambda k: (
            merged_sources_by_key[k].authority_tier,
            merged_sources_by_key[k].title.lower(),
        ),
    )

    key_to_source_id: dict[str, str] = {}
    final_sources: list[SourceRecord] = []
    source_by_id: dict[str, SourceRecord] = {}
    query_to_source_ids: dict[str, list[str]] = {}
    for idx, k in enumerate(sorted_keys, start=1):
        sid = f"SRC{idx}"
        key_to_source_id[k] = sid
        final_src = merged_sources_by_key[k].model_copy(update={"source_id": sid})
        final_sources.append(final_src)
        source_by_id[sid] = final_src
        for qid in final_src.grounding_metadata.get("matched_query_ids", []):
            if isinstance(qid, str) and qid:
                bucket = query_to_source_ids.setdefault(qid, [])
                if sid not in bucket:
                    bucket.append(sid)

    evidence_by_sig: dict[str, EvidenceItem] = {}
    evidence_order: list[str] = []

    for src_key, question_id, query_id, finding in pending_findings:
        resolved_sid = key_to_source_id.get(src_key)
        if not resolved_sid or not finding.extracted_fact.strip():
            continue
        fact_clean = " ".join(finding.extracted_fact.strip().split())
        norm_fact_sig = re.sub(r"[^a-z0-9]+", " ", fact_clean.lower()).strip()
        sig = f"{resolved_sid}::{norm_fact_sig}"

        stance_val: Literal["supports", "qualifies", "conflicts"] = (
            "conflicts"
            if finding.stance == "conflicts"
            else ("qualifies" if finding.stance == "qualifies" else "supports")
        )

        if sig in evidence_by_sig:
            existing_ev = evidence_by_sig[sig]
            q_ids = list(existing_ev.question_ids)
            if question_id and question_id not in q_ids:
                q_ids.append(question_id)
            sq_ids = list(existing_ev.query_ids)
            if query_id and query_id not in sq_ids:
                sq_ids.append(query_id)
            evidence_by_sig[sig] = existing_ev.model_copy(
                update={"question_ids": q_ids, "query_ids": sq_ids}
            )
            continue

        src_obj = source_by_id[resolved_sid]
        pub_year = parse_publication_year(finding.publication_date or src_obj.publication_date)
        ev_id = f"EV{len(evidence_order) + 1}"
        ev_item = EvidenceItem(
            evidence_id=ev_id,
            source_id=resolved_sid,
            question_ids=[question_id] if question_id else [],
            query_ids=[query_id] if query_id else [],
            extracted_fact=fact_clean,
            direct_snippet=finding.direct_snippet.strip() if finding.direct_snippet else None,
            model_interpretation=(
                finding.model_interpretation.strip() if finding.model_interpretation else None
            ),
            stance=stance_val,
            topic_tags=list(finding.topic_tags),
            geographic_relevance=finding.geographic_scope or src_obj.geographic_scope,
            crop_stage_relevance=finding.crop_stage_relevance or "General",
            publication_year=pub_year,
        )
        evidence_by_sig[sig] = ev_item
        evidence_order.append(sig)

    final_evidence = [evidence_by_sig[sig] for sig in evidence_order]

    if explicit_claims is not None:
        claims = _remap_explicit_claims(explicit_claims, final_evidence)
    else:
        claims = derive_claims_from_evidence(final_evidence, questions)

    return AggregatedEvidenceBundle(
        sources=final_sources,
        evidence_items=final_evidence,
        claims=claims,
        executed_web_queries=executed_queries,
        query_to_source_ids=query_to_source_ids,
        duplicate_merges=duplicate_merges,
        warnings=warnings,
    )


def _remap_explicit_claims(
    claims: list[ResearchClaim],
    evidence_items: list[EvidenceItem],
) -> list[ResearchClaim]:
    valid_ev_ids = {ev.evidence_id for ev in evidence_items}
    ev_to_src = {ev.evidence_id: ev.source_id for ev in evidence_items}
    remapped: list[ResearchClaim] = []
    for idx, clm in enumerate(claims, start=1):
        cat, is_presc = classify_claim_category(clm.statement)
        kept_evs = [eid for eid in clm.candidate_evidence_ids if eid in valid_ev_ids]
        derived_srcs = list(dict.fromkeys(ev_to_src[eid] for eid in kept_evs))
        remapped.append(
            clm.model_copy(
                update={
                    "claim_id": clm.claim_id or f"CLM{idx}",
                    "category": clm.category
                    if clm.category != ClaimCategory.GENERAL_AGRONOMY
                    else cat,
                    "is_prescription_instruction": clm.is_prescription_instruction or is_presc,
                    "candidate_evidence_ids": kept_evs,
                    "candidate_source_ids": derived_srcs or list(clm.candidate_source_ids),
                }
            )
        )
    return remapped


def derive_claims_from_evidence(
    evidence_items: list[EvidenceItem],
    questions: list[ResearchQuestion],
) -> list[ResearchClaim]:
    """Synthesize candidate ResearchClaims grouped by topic tags or research questions."""
    if not evidence_items:
        return [
            ResearchClaim(
                claim_id=f"CLM{idx}",
                statement=f"Verified research guidance for: {rq.question}",
                question_id=rq.question_id,
                category=classify_claim_category(rq.question)[0],
                candidate_evidence_ids=[],
                candidate_source_ids=[],
                is_prescription_instruction=False,
            )
            for idx, rq in enumerate(questions, start=1)
        ]

    tag_groups: dict[str, list[EvidenceItem]] = {}
    untagged: list[EvidenceItem] = []

    for ev in evidence_items:
        if ev.topic_tags:
            primary_tag = ev.topic_tags[0]
            tag_groups.setdefault(primary_tag, []).append(ev)
        else:
            untagged.append(ev)

    claims: list[ResearchClaim] = []

    for _tag, group in tag_groups.items():
        primary = next((e for e in group if e.stance == "supports"), group[0])
        cat, is_presc = classify_claim_category(primary.extracted_fact)
        ev_ids = [e.evidence_id for e in group]
        src_ids = list(dict.fromkeys(e.source_id for e in group))
        q_id: str | None = primary.question_ids[0] if primary.question_ids else None
        claims.append(
            ResearchClaim(
                claim_id=f"CLM{len(claims) + 1}",
                statement=primary.extracted_fact,
                question_id=q_id,
                category=cat,
                candidate_evidence_ids=ev_ids,
                candidate_source_ids=src_ids,
                is_prescription_instruction=is_presc,
            )
        )

    # Consolidate untagged evidence items sharing the same normalized statement
    untagged_groups: list[list[EvidenceItem]] = []
    untagged_tokens: list[set[str]] = []
    for ev in untagged:
        tokens = {w for w in re.findall(r"[a-z0-9]+", ev.extracted_fact.lower()) if len(w) >= 3}
        merged = False
        for idx_g, existing_toks in enumerate(untagged_tokens):
            union = tokens | existing_toks
            if union and (len(tokens & existing_toks) / len(union)) >= 0.78:
                untagged_groups[idx_g].append(ev)
                merged = True
                break
        if not merged:
            untagged_groups.append([ev])
            untagged_tokens.append(tokens)

    for u_group in untagged_groups:
        primary_u = u_group[0]
        cat, is_presc = classify_claim_category(primary_u.extracted_fact)
        q_id = primary_u.question_ids[0] if primary_u.question_ids else None
        ev_ids = [e.evidence_id for e in u_group]
        src_ids = list(dict.fromkeys(e.source_id for e in u_group))
        claims.append(
            ResearchClaim(
                claim_id=f"CLM{len(claims) + 1}",
                statement=primary_u.extracted_fact,
                question_id=q_id,
                category=cat,
                candidate_evidence_ids=ev_ids,
                candidate_source_ids=src_ids,
                is_prescription_instruction=is_presc,
            )
        )

    covered_q_ids = {c.question_id for c in claims if c.question_id}
    for rq in questions:
        if rq.question_id not in covered_q_ids:
            cat, is_presc = classify_claim_category(rq.question)
            claims.append(
                ResearchClaim(
                    claim_id=f"CLM{len(claims) + 1}",
                    statement=f"Established research findings addressing: {rq.question}",
                    question_id=rq.question_id,
                    category=cat,
                    candidate_evidence_ids=[],
                    candidate_source_ids=[],
                    is_prescription_instruction=is_presc,
                )
            )

    return claims
