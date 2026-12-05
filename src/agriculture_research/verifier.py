"""Deterministic Evidence Verifier enforcing alignment, authority, recency, and safety rules."""

from __future__ import annotations

import re
from datetime import date

from agriculture_research.evidence import classify_claim_category, parse_publication_year
from agriculture_research.models import (
    SOURCE_TYPE_LABELS,
    AgriculturalContext,
    ClaimAssessment,
    ClaimCategory,
    EvidenceItem,
    ResearchClaim,
    SourceRecord,
    SourceType,
    VerificationStatus,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "under",
        "when",
        "where",
        "while",
        "such",
        "can",
        "may",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "than",
        "more",
        "less",
        "also",
        "their",
        "they",
        "them",
        "these",
        "those",
        "about",
    }
)

_CONTRADICTION_PAIRS: tuple[tuple[set[str], set[str]], ...] = (
    (
        {"increases", "improves", "maintains", "no yield loss", "preserves yield"},
        {"reduces", "decreases", "yield penalty", "yield loss", "lowers marketable"},
    ),
    (
        {"flood", "heavy single irrigation", "saturate", "overhead deluge"},
        {"avoid saturation", "slow pulsed", "cycle and soak", "hypoxia", "waterlogging"},
    ),
)


def _content_tokens(text: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3}
    return words - _STOPWORDS


def compute_claim_evidence_alignment(claim_text: str, evidence_text: str) -> float:
    """Compute deterministic lexical/concept alignment in [0.0, 1.0] between claim and evidence."""
    c_tokens = _content_tokens(claim_text)
    e_tokens = _content_tokens(evidence_text)
    if not c_tokens or not e_tokens:
        return 0.0
    overlap = len(c_tokens & e_tokens)
    recall_on_claim = overlap / len(c_tokens)
    jaccard = overlap / len(c_tokens | e_tokens)
    score = (0.7 * recall_on_claim) + (0.3 * jaccard)
    return round(min(1.0, max(0.0, score)), 3)


def _detect_textual_conflict(text_a: str, text_b: str) -> bool:
    low_a = text_a.lower()
    low_b = text_b.lower()
    for pos_terms, neg_terms in _CONTRADICTION_PAIRS:
        a_pos = any(t in low_a for t in pos_terms)
        b_neg = any(t in low_b for t in neg_terms)
        a_neg = any(t in low_a for t in neg_terms)
        b_pos = any(t in low_b for t in pos_terms)
        if (a_pos and b_neg) or (a_neg and b_pos):
            return True
    return False


def _evaluate_recency(years: list[int]) -> tuple[str, bool]:
    """Return human-readable recency assessment and whether all dated evidence is stale
    (>15 yrs).
    """
    if not years:
        return "Publication date not specified in metadata; treat recency with caution.", False
    newest = max(years)
    oldest = min(years)
    age = max(0, date.today().year - newest)
    span_str = f"{newest}" if newest == oldest else f"{oldest}–{newest}"
    if age <= 6:
        return f"Current research ({span_str}).", False
    if age <= 15:
        return f"Established agronomic literature ({span_str}); verify local updates.", False
    return (
        f"Older literature ({span_str}, >{age} years old); "
        "confirm against current extension guides.",
        True,
    )


def _evaluate_geographic_relevance(
    context: AgriculturalContext,
    sources: list[SourceRecord],
    evidence_items: list[EvidenceItem],
) -> tuple[str, bool]:
    scopes = [
        s
        for s in [
            *(src.geographic_scope for src in sources),
            *(e.geographic_relevance for e in evidence_items),
        ]
        if s and s != "General / Unspecified" and s != "General"
    ]
    if not context.location:
        if scopes:
            unique_scopes = list(dict.fromkeys(scopes))
            return (
                f"User location not specified; sources cover {', '.join(unique_scopes[:3])}. "
                "Local climate/ETo validation required.",
                True,
            )
        return "User location not specified; general agronomic scope.", True

    loc_lower = context.location.lower()
    for scope in scopes:
        if (
            loc_lower in scope.lower()
            or scope.lower() in loc_lower
            or "global" in scope.lower()
            or "united states" in scope.lower()
        ):
            return f"Applicable to {context.location} ({scope}).", True

    if scopes:
        return (
            f"Regional mismatch/transferability caution: user specified '{context.location}', "
            f"while retrieved evidence reflects '{scopes[0]}'.",
            False,
        )
    return f"General scope; not yet calibrated to '{context.location}'.", True


def _evaluate_crop_and_stage_relevance(
    context: AgriculturalContext,
    sources: list[SourceRecord],
    evidence_items: list[EvidenceItem],
) -> tuple[str, bool]:
    if not context.crop:
        return "General crop applicability (no specific crop requested).", True

    target_crop = context.crop.lower()
    mentioned_crops = {
        c.lower() for src in sources for c in src.crop_applicability if c and c.strip()
    }
    text_mentions_crop = any(target_crop in ev.extracted_fact.lower() for ev in evidence_items)

    crop_matches = (
        not mentioned_crops
        or target_crop in mentioned_crops
        or "general" in mentioned_crops
        or "vegetables" in mentioned_crops
        or text_mentions_crop
    )
    if not crop_matches:
        return (
            f"Crop mismatch: user asked about '{context.crop}', but evidence pertains to "
            f"{', '.join(sorted(mentioned_crops))}.",
            False,
        )

    if context.growth_stage:
        stage_lower = context.growth_stage.lower()
        stage_hit = any(
            stage_lower in ev.crop_stage_relevance.lower()
            or stage_lower.split()[0] in ev.extracted_fact.lower()
            for ev in evidence_items
        )
        if stage_hit:
            return f"Directly addresses {context.crop} at {context.growth_stage}.", True
        return (
            f"Applies to {context.crop}, though exact stage '{context.growth_stage}' requires "
            "stage-specific verification.",
            True,
        )

    return (
        f"Applies to {context.crop}; growth-stage nuances noted across vegetative, flowering, "
        "fruit set, and ripening phases.",
        True,
    )


def verify_claims(
    claims: list[ResearchClaim],
    evidence_items: list[EvidenceItem],
    sources: list[SourceRecord],
    context: AgriculturalContext,
) -> list[ClaimAssessment]:
    """Deterministically evaluate every ResearchClaim into SUPPORTED, PARTIALLY_SUPPORTED,
    CONFLICTING, or UNKNOWN.
    """
    ev_by_id = {ev.evidence_id: ev for ev in evidence_items}
    src_by_id = {src.source_id: src for src in sources}
    assessments: list[ClaimAssessment] = []

    for claim in claims:
        inferred_cat, inferred_presc = classify_claim_category(claim.statement)
        category = (
            claim.category if claim.category != ClaimCategory.GENERAL_AGRONOMY else inferred_cat
        )
        is_prescription = (
            claim.is_prescription_instruction
            or inferred_presc
            or category
            in {ClaimCategory.DOSAGE_OR_CHEMICAL, ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION}
        )

        matched_evs: list[tuple[EvidenceItem, float]] = []
        seen_ev_ids: set[str] = set()

        for eid in claim.candidate_evidence_ids:
            if eid in ev_by_id:
                ev_obj = ev_by_id[eid]
                align = compute_claim_evidence_alignment(claim.statement, ev_obj.extracted_fact)
                effective_align = max(align, 0.65) if ev_obj.source_id in src_by_id else align
                matched_evs.append((ev_obj, effective_align))
                seen_ev_ids.add(eid)

        for ev_obj in evidence_items:
            if ev_obj.evidence_id in seen_ev_ids or ev_obj.source_id not in src_by_id:
                continue
            align = compute_claim_evidence_alignment(claim.statement, ev_obj.extracted_fact)
            same_tag = False
            if matched_evs and matched_evs[0][0].topic_tags and ev_obj.topic_tags:
                same_tag = bool(set(matched_evs[0][0].topic_tags) & set(ev_obj.topic_tags))
            if align >= 0.30 or same_tag:
                matched_evs.append((ev_obj, max(align, 0.55 if same_tag else align)))
                seen_ev_ids.add(ev_obj.evidence_id)

        valid_evs = [
            (ev_obj, score)
            for ev_obj, score in matched_evs
            if ev_obj.source_id in src_by_id and score >= 0.25
        ]

        if not valid_evs:
            missing_reason = (
                "High-stakes chemical dosage or fixed irrigation prescription requires verified "
                "local extension label/rate evidence, which was not retrieved."
                if is_prescription
                else "No retrieved authoritative source evidence aligned with this claim."
            )
            assessments.append(
                ClaimAssessment(
                    claim_id=claim.claim_id,
                    claim_statement=claim.statement,
                    category=category,
                    status=VerificationStatus.UNKNOWN,
                    alignment_score=0.0,
                    authority_tier_best=None,
                    authority_assessment="No verified supporting sources.",
                    recency_assessment="No dated evidence available.",
                    geographic_relevance="Unverified.",
                    crop_stage_relevance="Unverified.",
                    exact_support_rationale="Claim lacks supporting retrieved "
                    "evidence and is suppressed from "
                    "established findings.",
                    missing_evidence_note=missing_reason,
                    is_safety_suppressed=is_prescription,
                    suppression_reason=missing_reason,
                    allow_as_established_finding=False,
                )
            )
            continue

        supporting_evs: list[EvidenceItem] = []
        qualifying_evs: list[EvidenceItem] = []
        conflicting_evs: list[EvidenceItem] = []

        best_alignment = max(score for _, score in valid_evs)
        anchor_text = valid_evs[0][0].extracted_fact

        for ev_obj, _score in valid_evs:
            if ev_obj.stance == "conflicts":
                conflicting_evs.append(ev_obj)
            elif ev_obj.stance == "qualifies":
                if _detect_textual_conflict(anchor_text, ev_obj.extracted_fact):
                    conflicting_evs.append(ev_obj)
                else:
                    qualifying_evs.append(ev_obj)
            else:
                if supporting_evs and _detect_textual_conflict(
                    supporting_evs[0].extracted_fact, ev_obj.extracted_fact
                ):
                    conflicting_evs.append(ev_obj)
                else:
                    supporting_evs.append(ev_obj)

        pos_evs = supporting_evs + qualifying_evs
        pos_src_ids = list(dict.fromkeys(e.source_id for e in pos_evs))
        conf_src_ids = list(dict.fromkeys(e.source_id for e in conflicting_evs))
        involved_sources = [
            src_by_id[sid]
            for sid in dict.fromkeys([*pos_src_ids, *conf_src_ids])
            if sid in src_by_id
        ]

        best_tier = min((s.authority_tier for s in involved_sources), default=8)
        trusted_pos_sources = [
            src_by_id[sid]
            for sid in pos_src_ids
            if sid in src_by_id and src_by_id[sid].authority_tier <= 7
        ]
        best_type = (
            min(involved_sources, key=lambda s: s.authority_tier).source_type
            if involved_sources
            else SourceType.OTHER_WEB
        )
        authority_desc = (
            f"Best source tier {best_tier} ({SOURCE_TYPE_LABELS[best_type]}); "
            f"{len(trusted_pos_sources)} trusted institutional/peer-reviewed source(s)."
        )

        years: list[int] = []
        for ev_obj, _ in valid_evs:
            if ev_obj.publication_year:
                years.append(ev_obj.publication_year)
            else:
                src_year = parse_publication_year(src_by_id[ev_obj.source_id].publication_date)
                if src_year:
                    years.append(src_year)
        recency_desc, is_stale = _evaluate_recency(years)

        geo_desc, geo_ok = _evaluate_geographic_relevance(
            context,
            involved_sources,
            [e for e, _ in valid_evs],
        )
        crop_desc, crop_ok = _evaluate_crop_and_stage_relevance(
            context,
            involved_sources,
            [e for e, _ in valid_evs],
        )

        if conflicting_evs and pos_evs:
            conflict_snippets = "; ".join(
                f"[{e.source_id}] {e.extracted_fact}" for e in conflicting_evs[:2]
            )
            assessments.append(
                ClaimAssessment(
                    claim_id=claim.claim_id,
                    claim_statement=claim.statement,
                    category=category,
                    status=VerificationStatus.CONFLICTING,
                    supporting_source_ids=pos_src_ids,
                    conflicting_source_ids=conf_src_ids,
                    supporting_evidence_ids=[e.evidence_id for e in pos_evs],
                    conflicting_evidence_ids=[e.evidence_id for e in conflicting_evs],
                    alignment_score=best_alignment,
                    authority_tier_best=best_tier,
                    authority_assessment=authority_desc,
                    recency_assessment=recency_desc,
                    geographic_relevance=geo_desc,
                    crop_stage_relevance=crop_desc,
                    exact_support_rationale=(
                        "Retrieved authoritative sources report divergent or context-dependent "
                        "outcomes for this claim."
                    ),
                    conflict_note=f"Counter-evidence or trade-off reported: {conflict_snippets}",
                    allow_as_established_finding=False,
                )
            )
            continue

        if conflicting_evs and not pos_evs:
            assessments.append(
                ClaimAssessment(
                    claim_id=claim.claim_id,
                    claim_statement=claim.statement,
                    category=category,
                    status=VerificationStatus.CONFLICTING,
                    supporting_source_ids=[],
                    conflicting_source_ids=conf_src_ids,
                    supporting_evidence_ids=[],
                    conflicting_evidence_ids=[e.evidence_id for e in conflicting_evs],
                    alignment_score=best_alignment,
                    authority_tier_best=best_tier,
                    authority_assessment=authority_desc,
                    recency_assessment=recency_desc,
                    geographic_relevance=geo_desc,
                    crop_stage_relevance=crop_desc,
                    exact_support_rationale="Retrieved evidence directly contradicts this claim.",
                    conflict_note="; ".join(
                        f"[{e.source_id}] {e.extracted_fact}" for e in conflicting_evs[:2]
                    ),
                    allow_as_established_finding=False,
                )
            )
            continue

        if is_prescription:
            assessments.append(
                ClaimAssessment(
                    claim_id=claim.claim_id,
                    claim_statement=claim.statement,
                    category=category,
                    status=VerificationStatus.UNKNOWN,
                    supporting_source_ids=[],
                    conflicting_source_ids=[],
                    supporting_evidence_ids=[],
                    conflicting_evidence_ids=[],
                    alignment_score=best_alignment,
                    authority_tier_best=best_tier,
                    authority_assessment=authority_desc,
                    recency_assessment=recency_desc,
                    geographic_relevance=geo_desc,
                    crop_stage_relevance=crop_desc,
                    exact_support_rationale=(
                        "Actionable chemical dosages, fertilizer rates, and fixed site-blind "
                        "irrigation schedules cannot be verified without local lab tests, labels, "
                        "and professional agronomic inspection."
                    ),
                    missing_evidence_note=(
                        "Suppressed per safety policy: requires site-specific calibration and "
                        "registered local extension/label verification."
                    ),
                    is_safety_suppressed=True,
                    suppression_reason=(
                        "Safety policy: chemical dosages, fertilizer rates, and fixed site-blind "
                        "irrigation schedules require local lab/extension calibration."
                    ),
                    allow_as_established_finding=False,
                )
            )
            continue

        only_qualified = len(supporting_evs) == 0 and len(qualifying_evs) > 0
        has_trusted_authority = len(trusted_pos_sources) >= 1

        if (
            not has_trusted_authority
            or only_qualified
            or not crop_ok
            or not geo_ok
            or is_stale
            or best_alignment < 0.55
        ):
            reasons: list[str] = []
            if not has_trusted_authority:
                reasons.append("backed only by general web sources outside tiers 1–7")
            if only_qualified:
                reasons.append("evidence includes important scope qualifications")
            if not crop_ok:
                reasons.append("crop applicability differs from target crop")
            if not geo_ok:
                reasons.append("geographic scope differs from requested location")
            if is_stale:
                reasons.append("literature is older than 15 years")
            if best_alignment < 0.55:
                reasons.append("partial lexical/scope alignment with exact claim")

            rationale = (
                "Partially supported (" + "; ".join(reasons) + ")."
                if reasons
                else "Supported conditionally depending on local field variables."
            )
            allow_partial = has_trusted_authority and crop_ok
            partial_suppression = (
                None
                if allow_partial
                else (
                    "Excluded from established findings: "
                    + (
                        "backed only by unclassified Tier-8 web sources."
                        if not has_trusted_authority
                        else "source crop scope does not match target crop."
                    )
                )
            )
            assessments.append(
                ClaimAssessment(
                    claim_id=claim.claim_id,
                    claim_statement=claim.statement,
                    category=category,
                    status=VerificationStatus.PARTIALLY_SUPPORTED,
                    supporting_source_ids=pos_src_ids,
                    conflicting_source_ids=[],
                    supporting_evidence_ids=[e.evidence_id for e in pos_evs],
                    conflicting_evidence_ids=[],
                    alignment_score=best_alignment,
                    authority_tier_best=best_tier,
                    authority_assessment=authority_desc,
                    recency_assessment=recency_desc,
                    geographic_relevance=geo_desc,
                    crop_stage_relevance=crop_desc,
                    exact_support_rationale=rationale,
                    missing_evidence_note="Local field confirmation required "
                    "before operationalizing.",
                    is_safety_suppressed=False,
                    suppression_reason=partial_suppression,
                    allow_as_established_finding=allow_partial,
                )
            )
            continue

        assessments.append(
            ClaimAssessment(
                claim_id=claim.claim_id,
                claim_statement=claim.statement,
                category=category,
                status=VerificationStatus.SUPPORTED,
                supporting_source_ids=pos_src_ids,
                conflicting_source_ids=[],
                supporting_evidence_ids=[e.evidence_id for e in pos_evs],
                conflicting_evidence_ids=[],
                alignment_score=best_alignment,
                authority_tier_best=best_tier,
                authority_assessment=authority_desc,
                recency_assessment=recency_desc,
                geographic_relevance=geo_desc,
                crop_stage_relevance=crop_desc,
                exact_support_rationale=(
                    "Directly supported by trusted agricultural research/extension source(s) "
                    f"({', '.join(pos_src_ids)})."
                ),
                allow_as_established_finding=True,
            )
        )

    return assessments
