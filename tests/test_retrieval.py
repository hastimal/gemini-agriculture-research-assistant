"""Tests for Source Policy classification, URL canonicalization, and Gemini Search Grounding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agriculture_research.config import Settings
from agriculture_research.models import AgriculturalContext, SearchQuery, SourceType
from agriculture_research.retrieval import (
    GeminiSearchRetrievalBackend,
    canonicalize_url,
    classify_agricultural_source,
    extract_grounding_metadata_safely,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "grounding_sample.json"


@pytest.mark.parametrize(
    ("url", "title", "expected_type", "expected_tier"),
    [
        (
            "https://www.ars.usda.gov/research/tomato-irrigation/",
            "USDA-ARS Water Management",
            SourceType.USDA_ARS,
            1,
        ),
        (
            "https://www.fao.org/3/i2800e/i2800e.pdf",
            "FAO Irrigation Paper 66",
            SourceType.FAO,
            2,
        ),
        (
            "https://www.cdfa.ca.gov/water-efficiency/",
            "California Department of Food and Agriculture",
            SourceType.GOVERNMENT_AGENCY,
            3,
        ),
        (
            "https://edis.ifas.ufl.edu/publication/hs1195",
            "UF/IFAS Extension Tomato Disorders",
            SourceType.LAND_GRANT_EXTENSION,
            4,
        ),
        (
            "https://www.drought.gov/sectors/agriculture",
            "NOAA NIDIS Agricultural Drought",
            SourceType.WEATHER_CLIMATE_AGENCY,
            5,
        ),
        (
            "https://www.sciencedirect.com/science/article/pii/S0378377422004128",
            "Agricultural Water Management Journal",
            SourceType.PEER_REVIEWED,
            6,
        ),
        (
            "https://www.cgiar.org/research/water-systems/",
            "CGIAR Water Systems",
            SourceType.RESEARCH_INSTITUTION,
            7,
        ),
        (
            "https://example-gardening-blog.com/watering-tomatoes",
            "Backyard Tomato Blog",
            SourceType.OTHER_WEB,
            8,
        ),
    ],
)
def test_source_policy_priority_order(
    url: str,
    title: str,
    expected_type: SourceType,
    expected_tier: int,
) -> None:
    source_type, tier, publisher = classify_agricultural_source(url, title)
    assert source_type == expected_type
    assert tier == expected_tier
    assert publisher


def test_canonicalize_url_strips_tracking_params_and_preserves_meaningful_params() -> None:
    raw = "HTTPS://WWW.FAO.ORG/land-water/tomato/?utm_source=search&id=42&fbclid=xyz123#section2"
    assert canonicalize_url(raw) == "https://fao.org/land-water/tomato?id=42"


def test_extract_grounding_metadata_from_fixture() -> None:
    sample = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    chunks = [
        SimpleNamespace(web=SimpleNamespace(title=c["title"], uri=c["uri"]))
        for c in sample["chunks"]
    ]
    supports = [
        SimpleNamespace(
            segment=SimpleNamespace(text=s["text"]),
            grounding_chunk_indices=s["chunk_indices"],
        )
        for s in sample["supports"]
    ]
    gm = SimpleNamespace(
        web_search_queries=sample["executed_queries"],
        grounding_chunks=chunks,
        grounding_supports=supports,
    )
    query = SearchQuery(query_id="SQ1", question_id="RQ1", query="tomato clay irrigation")
    context = AgriculturalContext(crop="tomato", location="Indiana")

    executed, sources, parsed_supports = extract_grounding_metadata_safely(gm, query, context)
    assert len(executed) == 2
    assert len(sources) == 3
    assert sources[0].source_type == SourceType.USDA_ARS
    assert sources[1].source_type == SourceType.FAO
    assert sources[2].source_type == SourceType.LAND_GRANT_EXTENSION
    assert "utm_source" not in sources[0].canonical_url
    assert len(parsed_supports) == 2


@pytest.mark.asyncio
async def test_gemini_retrieval_backend_handles_missing_grounding_without_fabricating_sources() -> (
    None
):
    class _UngroundedInteractions:
        async def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                id="int_ungrounded",
                model=kwargs.get("model", "gemini-3.8-flash"),
                output_text="Model prose with zero grounding citations.",
                steps=[],
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=_UngroundedInteractions()))
    backend = GeminiSearchRetrievalBackend(
        client=fake_client,
        settings=Settings(GEMINI_API_KEY="AIza" + "FakeUnitTestingKey987654"),
    )
    sq = SearchQuery(query_id="SQ1", question_id="RQ1", query="tomato drought")
    outcome = await backend.retrieve_for_query(sq, AgriculturalContext(crop="tomato"))
    assert outcome.sources == []
    assert outcome.findings == []
    assert outcome.warning is not None
    assert "no verifiable source URLs" in outcome.warning


@pytest.mark.asyncio
async def test_gemini_retrieval_backend_falls_back_to_secondary_model_on_error() -> None:
    calls: list[str] = []

    class _FallbackInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs["model"])
            if len(calls) == 1:
                raise RuntimeError("Model gemini-3.8-flash is not found (404)")
            text_out = "Subsurface drip conserves irrigation water in tomatoes."
            return SimpleNamespace(
                id="int_fb_1",
                model=kwargs["model"],
                output_text=text_out,
                steps=[
                    SimpleNamespace(
                        type="google_search_call",
                        arguments=SimpleNamespace(queries=["tomato drip usda"]),
                    ),
                    SimpleNamespace(
                        type="model_output",
                        content=[
                            SimpleNamespace(
                                type="text",
                                text=text_out,
                                annotations=[
                                    SimpleNamespace(
                                        type="url_citation",
                                        title="USDA-ARS Drip Study",
                                        url="https://ars.usda.gov/drip-tomato",
                                        start_index=0,
                                        end_index=len(text_out.encode("utf-8")),
                                    )
                                ],
                            )
                        ],
                    ),
                ],
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=_FallbackInteractions()))
    settings = Settings(
        GEMINI_API_KEY="AIza" + "FakeUnitTestingKey987654",
        GEMINI_MODEL="gemini-3.8-flash",
        GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
    )
    backend = GeminiSearchRetrievalBackend(client=fake_client, settings=settings)
    sq = SearchQuery(query_id="SQ1", question_id="RQ1", query="tomato drip")
    outcome = await backend.retrieve_for_query(sq, AgriculturalContext(crop="tomato"))
    assert calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert outcome.error is None
    assert len(outcome.sources) == 1
    assert outcome.sources[0].canonical_url == "https://ars.usda.gov/drip-tomato"
    assert len(outcome.findings) == 1
    assert outcome.executed_web_queries == ["tomato drip usda"]
