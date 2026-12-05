"""Trusted-source policy, Google Search grounding retrieval, and provider interfaces."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from google import genai
from google.genai import types

from agriculture_research.config import Settings, get_settings, redact_secrets
from agriculture_research.models import (
    SOURCE_AUTHORITY_PRIORITY,
    AgriculturalContext,
    SearchQuery,
    SourceRecord,
    SourceType,
)
from agriculture_research.telemetry import get_metrics_recorder, workflow_span

logger = logging.getLogger("agriculture_research.retrieval")

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "gclid",
        "fbclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "ref",
        "source",
    }
)

_USDA_HOSTS = (
    "ars.usda.gov",
    "nrcs.usda.gov",
    "nifa.usda.gov",
    "nal.usda.gov",
    "usda.gov",
)

_FAO_HOSTS = ("fao.org",)

_WEATHER_CLIMATE_HOSTS = (
    "noaa.gov",
    "weather.gov",
    "climate.gov",
    "drought.gov",
    "droughtmonitor.unl.edu",
    "wmo.int",
    "cimis.water.ca.gov",
)

_GOV_AGRI_HOSTS = (
    "cdfa.ca.gov",
    "texasagriculture.gov",
    "fdacs.gov",
    "agriculture.ny.gov",
    "agr.wa.gov",
    "oda.state.or.us",
    "epa.gov",
    "usgs.gov",
    "agriculture.gov.au",
    "agr.gc.ca",
    "gov.uk",
)

_EXTENSION_HOST_MARKERS = (
    "extension.org",
    "ucanr.edu",
    "tamu.edu",
    "ufl.edu",
    "ifas.ufl.edu",
    "cornell.edu",
    "purdue.edu",
    "umn.edu",
    "osu.edu",
    "psu.edu",
    "ncsu.edu",
    "uga.edu",
    "msu.edu",
    "iastate.edu",
    "wisc.edu",
    "colostate.edu",
    "oregonstate.edu",
    "wsu.edu",
    "unl.edu",
    "ksu.edu",
    "vt.edu",
    "clemson.edu",
    "auburn.edu",
    "rutgers.edu",
    "umd.edu",
    "arizona.edu",
    "nmsu.edu",
    "usu.edu",
)

_PEER_REVIEWED_HOSTS = (
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "mdpi.com",
    "frontiersin.org",
    "onlinelibrary.wiley.com",
    "wiley.com",
    "academic.oup.com",
    "ashs.org",
    "journals.ashs.org",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "plos.org",
    "journals.plos.org",
    "nature.com",
    "cambridge.org",
    "tandfonline.com",
    "doi.org",
)

_RESEARCH_INSTITUTION_HOSTS = (
    "cgiar.org",
    "cimmyt.org",
    "irri.org",
    "icrisat.org",
    "worldveg.org",
    "wur.nl",
    "csiro.au",
    "inrae.fr",
    "embrapa.br",
    "rothamsted.ac.uk",
    "noble.org",
)


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL for deterministic deduplication without altering meaningful query IDs."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _host_matches(host: str, candidates: tuple[str, ...]) -> bool:
    return any(host == dom or host.endswith(f".{dom}") for dom in candidates)


def classify_agricultural_source(
    url: str,
    title: str = "",
    publisher_hint: str = "",
) -> tuple[SourceType, int, str]:
    """Classify a source according to the 7-level Agricultural Source Policy.

    Returns:
        Tuple of (SourceType, authority_tier 1..8, inferred_publisher_name).
    """
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    combined_text = f"{title} {publisher_hint} {url}".lower()

    if _host_matches(host, _USDA_HOSTS) or "usda" in host:
        pub = publisher_hint or (
            "USDA Agricultural Research Service (ARS)"
            if "ars.usda.gov" in host or "agricultural research service" in combined_text
            else (
                "USDA Natural Resources Conservation Service (NRCS)"
                if "nrcs.usda.gov" in host
                else "United States Department of Agriculture (USDA)"
            )
        )
        return SourceType.USDA_ARS, SOURCE_AUTHORITY_PRIORITY[SourceType.USDA_ARS], pub

    if _host_matches(host, _FAO_HOSTS):
        pub = publisher_hint or "Food and Agriculture Organization of the United Nations (FAO)"
        return SourceType.FAO, SOURCE_AUTHORITY_PRIORITY[SourceType.FAO], pub

    if _host_matches(host, _WEATHER_CLIMATE_HOSTS):
        pub = publisher_hint or (
            "National Oceanic and Atmospheric Administration (NOAA) / NIDIS"
            if "noaa" in host or "drought.gov" in host or "weather.gov" in host
            else "Authoritative Weather & Climate Agency"
        )
        return (
            SourceType.WEATHER_CLIMATE_AGENCY,
            SOURCE_AUTHORITY_PRIORITY[SourceType.WEATHER_CLIMATE_AGENCY],
            pub,
        )

    if _host_matches(host, _GOV_AGRI_HOSTS) or (
        host.endswith(".gov")
        and any(k in combined_text for k in ("agricultur", "department", "water", "conservation"))
    ):
        pub = publisher_hint or f"Government Agricultural / Resource Agency ({host})"
        return (
            SourceType.GOVERNMENT_AGENCY,
            SOURCE_AUTHORITY_PRIORITY[SourceType.GOVERNMENT_AGENCY],
            pub,
        )

    if _host_matches(host, _EXTENSION_HOST_MARKERS) or (
        host.endswith(".edu")
        and any(
            k in combined_text for k in ("extension", "agronomy", "horticulture", "ipm", "crop")
        )
    ):
        pub = publisher_hint or f"Land-Grant University / Cooperative Extension ({host})"
        return (
            SourceType.LAND_GRANT_EXTENSION,
            SOURCE_AUTHORITY_PRIORITY[SourceType.LAND_GRANT_EXTENSION],
            pub,
        )

    if _host_matches(host, _PEER_REVIEWED_HOSTS):
        pub = publisher_hint or f"Peer-Reviewed Agricultural Journal ({host})"
        return (
            SourceType.PEER_REVIEWED,
            SOURCE_AUTHORITY_PRIORITY[SourceType.PEER_REVIEWED],
            pub,
        )

    if _host_matches(host, _RESEARCH_INSTITUTION_HOSTS) or host.endswith(".edu"):
        pub = publisher_hint or f"Agricultural Research Institution ({host})"
        return (
            SourceType.RESEARCH_INSTITUTION,
            SOURCE_AUTHORITY_PRIORITY[SourceType.RESEARCH_INSTITUTION],
            pub,
        )

    pub = publisher_hint or (host if host else "Unspecified Web Source")
    return SourceType.OTHER_WEB, SOURCE_AUTHORITY_PRIORITY[SourceType.OTHER_WEB], pub


@dataclass
class RawGroundingSupport:
    """Single text segment linked to grounding chunk indices from Google Search Grounding."""

    segment_text: str
    chunk_indices: list[int] = field(default_factory=list)


@dataclass
class RawRetrievedFinding:
    """Structured finding extracted from grounded search results for a SearchQuery."""

    extracted_fact: str
    direct_snippet: str | None = None
    model_interpretation: str | None = None
    source_url: str = ""
    source_title: str = ""
    publisher_hint: str = ""
    publication_date: str | None = None
    geographic_scope: str = "General / Unspecified"
    crop_applicability: list[str] = field(default_factory=list)
    crop_stage_relevance: str = "General"
    stance: str = "supports"
    topic_tags: list[str] = field(default_factory=list)


@dataclass
class QueryRetrievalOutcome:
    """Retrieval output for a single SearchQuery, preserving errors for partial-failure
    resilience.
    """

    query: SearchQuery
    executed_web_queries: list[str] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    findings: list[RawRetrievedFinding] = field(default_factory=list)
    supports: list[RawGroundingSupport] = field(default_factory=list)
    error: str | None = None
    warning: str | None = None


class RetrievalBackend(Protocol):
    """Provider interface allowing Gemini Search Grounding or future retrieval backends."""

    async def retrieve_for_query(
        self,
        query: SearchQuery,
        context: AgriculturalContext,
    ) -> QueryRetrievalOutcome:
        """Retrieve grounded agricultural evidence and source metadata for one SearchQuery."""


GROUNDED_RETRIEVAL_INSTRUCTION = """You are an agricultural research evidence gatherer.
Use Google Search grounding to retrieve current, factual agricultural research addressing the
query.

Source Priority Order (strictly prefer):
1. USDA and USDA Agricultural Research Service (ARS) / NRCS
2. FAO (Food and Agriculture Organization)
3. State and national agricultural agencies
4. Land-grant universities and Cooperative Extension programs (.edu)
5. NOAA, NIDIS (drought.gov), and authoritative weather/climate agencies
6. Peer-reviewed agricultural research journals
7. Reputable agricultural research institutions

Rules:
- Report concise factual statements strictly supported by retrieved sources.
- Note crop applicability, growth-stage distinctions, soil-type nuances, and any disagreements
across studies.
- NEVER fabricate source titles, URLs, publication dates, publishers, quotations, or
chemical/irrigation prescriptions.
- If retrieved sources do not address part of the question, state clearly that evidence was not
found.
"""


def extract_grounding_metadata_safely(
    grounding_metadata: Any,
    query: SearchQuery,
    context: AgriculturalContext,
) -> tuple[list[str], list[SourceRecord], list[RawGroundingSupport]]:
    """Extract executed web queries, verified SourceRecords, and segment supports from
    GroundingMetadata.

        Never fabricates URLs or titles: only chunks with real web URIs become SourceRecords.
    """
    if grounding_metadata is None:
        return [], [], []

    executed_queries: list[str] = []
    raw_queries = (
        getattr(grounding_metadata, "web_search_queries", None)
        or getattr(grounding_metadata, "webSearchQueries", None)
        or []
    )
    if isinstance(raw_queries, list):
        for q in raw_queries:
            if isinstance(q, str) and q.strip():
                executed_queries.append(q.strip())

    raw_chunks = (
        getattr(grounding_metadata, "grounding_chunks", None)
        or getattr(grounding_metadata, "groundingChunks", None)
        or []
    )

    chunk_sources: list[SourceRecord] = []
    retrieval_today = date.today().isoformat()
    crop_list = [context.crop] if context.crop else []

    if isinstance(raw_chunks, list):
        for idx, chunk in enumerate(raw_chunks):
            web = getattr(chunk, "web", None)
            if web is None:
                continue
            raw_uri = getattr(web, "uri", None) or getattr(web, "url", None)
            if not raw_uri or not str(raw_uri).strip():
                continue
            uri_str = str(raw_uri).strip()
            canonical = canonicalize_url(uri_str)
            if not canonical:
                continue
            raw_title = getattr(web, "title", None)
            title_str = (
                str(raw_title).strip()
                if raw_title and str(raw_title).strip()
                else urlparse(canonical).netloc or "Untitled Web Source"
            )
            source_type, tier, publisher = classify_agricultural_source(canonical, title_str)
            chunk_sources.append(
                SourceRecord(
                    source_id=f"{query.query_id}_C{idx + 1}",
                    title=title_str,
                    canonical_url=canonical,
                    raw_urls=[uri_str],
                    publisher=publisher,
                    source_type=source_type,
                    authority_tier=tier,
                    publication_date=None,
                    retrieval_date=retrieval_today,
                    geographic_scope=context.location or "General / Unspecified",
                    crop_applicability=list(crop_list),
                    supporting_snippets=[],
                    grounding_metadata={
                        "query_id": query.query_id,
                        "chunk_index": idx,
                    },
                )
            )

    supports: list[RawGroundingSupport] = []
    raw_supports = (
        getattr(grounding_metadata, "grounding_supports", None)
        or getattr(grounding_metadata, "groundingSupports", None)
        or []
    )
    if isinstance(raw_supports, list):
        for sup in raw_supports:
            segment = getattr(sup, "segment", None)
            seg_text = getattr(segment, "text", None) if segment is not None else None
            indices = (
                getattr(sup, "grounding_chunk_indices", None)
                or getattr(sup, "groundingChunkIndices", None)
                or []
            )
            if seg_text and str(seg_text).strip():
                valid_indices = [int(i) for i in indices if isinstance(i, int)]
                supports.append(
                    RawGroundingSupport(
                        segment_text=str(seg_text).strip(),
                        chunk_indices=valid_indices,
                    )
                )

    return executed_queries, chunk_sources, supports


class GeminiSearchRetrievalBackend:
    """Official Google GenAI SDK + Google Search Grounding retrieval backend."""

    def __init__(
        self,
        client: genai.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        api_key = self._settings.resolved_api_key()
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured; cannot execute live Google Search grounding."
            )
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def retrieve_for_query(
        self,
        query: SearchQuery,
        context: AgriculturalContext,
    ) -> QueryRetrievalOutcome:
        """Run a single grounded search request and extract verified sources and evidence
        segments.
        """
        try:
            client = self._get_client()
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            return QueryRetrievalOutcome(query=query, error=safe_err)

        context_bits = [
            f"Crop: {context.crop or 'unspecified'}",
            f"Soil: {context.soil_type or 'unspecified'}",
            f"Condition: {context.observed_condition or 'unspecified'}",
            f"Growth Stage: {context.growth_stage or 'unspecified'}",
            f"Location: {context.location or 'unspecified'}",
        ]
        prompt = (
            f"Research Sub-Question ({query.question_id}): {query.rationale}\n"
            f"Search Query: {query.query}\n"
            f"Agronomic Context: {'; '.join(context_bits)}\n"
            f"Preferred Authoritative Domains: {', '.join(query.preferred_domains[:6])}\n\n"
            "Summarize only factual findings grounded in retrieved agricultural sources."
        )

        grounding_tool = types.Tool(google_search=types.GoogleSearch())
        config = types.GenerateContentConfig(
            system_instruction=GROUNDED_RETRIEVAL_INSTRUCTION,
            tools=[grounding_tool],
            temperature=0.0,
        )

        response: Any = None
        last_exc: Exception | None = None
        models_to_try = [self._settings.gemini_model]
        if (
            self._settings.gemini_fallback_model
            and self._settings.gemini_fallback_model not in models_to_try
        ):
            models_to_try.append(self._settings.gemini_fallback_model)

        for model_name in models_to_try:
            try:
                with workflow_span(
                    "agriculture_research.google_search_grounding",
                    attributes={
                        "workflow.stage": "google_search_grounding",
                        "gen_ai.operation": "google_search_grounding",
                        "gen_ai.request.model": model_name,
                        "research.mode": "live",
                    },
                ):
                    response = await client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                get_metrics_recorder().record_grounding_failure(
                    mode="live",
                    error_type=type(exc).__name__,
                    surface=self._settings.agri_execution_surface,
                )
                logger.warning(
                    "Grounded search model attempt failed",
                    extra={
                        "structured_data": {
                            "query_id": query.query_id,
                            "model": model_name,
                            "error": str(exc),
                        }
                    },
                )

        if last_exc is not None or response is None:
            safe_err = redact_secrets(str(last_exc) if last_exc else "Empty Gemini response")
            return QueryRetrievalOutcome(query=query, error=safe_err)

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return QueryRetrievalOutcome(
                query=query,
                warning=f"No candidates returned by Gemini for {query.query_id}.",
            )

        candidate = candidates[0]
        grounding_metadata = getattr(candidate, "grounding_metadata", None)
        executed_queries, sources, supports = extract_grounding_metadata_safely(
            grounding_metadata,
            query=query,
            context=context,
        )

        if not sources:
            get_metrics_recorder().record_grounding_failure(
                mode="live",
                error_type="EmptyGroundingSources",
                surface=self._settings.agri_execution_surface,
            )
            return QueryRetrievalOutcome(
                query=query,
                executed_web_queries=executed_queries,
                warning=(
                    f"Grounding metadata returned no verifiable source URLs for {query.query_id}; "
                    "ungrounded model text was not promoted to verified evidence."
                ),
            )

        findings: list[RawRetrievedFinding] = []
        if supports:
            for sup in supports:
                for chunk_idx in sup.chunk_indices:
                    if 0 <= chunk_idx < len(sources):
                        src = sources[chunk_idx]
                        src.supporting_snippets.append(sup.segment_text)
                        findings.append(
                            RawRetrievedFinding(
                                extracted_fact=sup.segment_text,
                                direct_snippet=sup.segment_text,
                                model_interpretation=None,
                                source_url=src.canonical_url,
                                source_title=src.title,
                                publisher_hint=src.publisher,
                                geographic_scope=src.geographic_scope,
                                crop_applicability=list(src.crop_applicability),
                                crop_stage_relevance=context.growth_stage or "General",
                                stance=_infer_segment_stance(sup.segment_text),
                            )
                        )
        else:
            response_text = (getattr(response, "text", None) or "").strip()
            if response_text and sources:
                primary_src = sorted(sources, key=lambda s: s.authority_tier)[0]
                first_sentence = response_text.split(". ")[0].strip()
                if first_sentence:
                    findings.append(
                        RawRetrievedFinding(
                            extracted_fact=first_sentence,
                            direct_snippet=None,
                            model_interpretation=(
                                "Synthesized from grounded response without segment-level "
                                "grounding_supports indices."
                            ),
                            source_url=primary_src.canonical_url,
                            source_title=primary_src.title,
                            publisher_hint=primary_src.publisher,
                            geographic_scope=primary_src.geographic_scope,
                            crop_applicability=list(primary_src.crop_applicability),
                            crop_stage_relevance=context.growth_stage or "General",
                            stance="qualifies",
                        )
                    )

        return QueryRetrievalOutcome(
            query=query,
            executed_web_queries=executed_queries,
            sources=sources,
            findings=findings,
            supports=supports,
        )


def _infer_segment_stance(text: str) -> str:
    lowered = text.lower()
    if any(
        marker in lowered
        for marker in (
            "however",
            "contrary to",
            "in contrast",
            "conflicting",
            "yield loss",
            "reduces marketable yield",
            "disagree",
        )
    ):
        return "qualifies"
    return "supports"
