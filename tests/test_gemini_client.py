"""Tests for the isolated Gemini Interactions API provider, fallback, and citation parser."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agriculture_research.config import ConfigurationError, Settings
from agriculture_research.gemini_client import (
    GeminiErrorKind,
    GeminiInteractionError,
    InteractionsService,
    clear_model_validation_cache,
    parse_interaction_response,
)


class _AuthError(Exception):
    status_code = 401


class _NotFoundError(Exception):
    status_code = 404


class _QuotaError(Exception):
    status_code = 429


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_model_validation_cache()


@pytest.mark.asyncio
async def test_interactions_primary_model_success() -> None:
    calls: list[dict[str, Any]] = []

    class _OkInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                id="int_ok",
                model=kwargs["model"],
                output_text="Drip irrigation improves water efficiency.",
                steps=[],
            )

    client = SimpleNamespace(aio=SimpleNamespace(interactions=_OkInteractions()))
    svc = InteractionsService(
        client=client,
        settings=Settings(
            GEMINI_API_KEY="AIza" + "FakeUnitKey111111111",
            GEMINI_MODEL="gemini-3.8-flash",
            GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        ),
    )

    resolved, warn = await svc.validate_startup_models()
    assert resolved == "gemini-3.8-flash"
    assert warn is None

    res = await svc.create_interaction(input_text="Test prompt", operation="plan")
    assert res.model_used == "gemini-3.8-flash"
    assert res.used_fallback_model is False
    assert res.fallback_warning is None
    assert calls[0]["model"] == "gemini-3.8-flash"


@pytest.mark.asyncio
async def test_interactions_primary_unavailable_falls_back_cleanly() -> None:
    calls: list[str] = []

    class _FallbackInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs["model"])
            if kwargs["model"] == "gemini-3.8-flash":
                raise _NotFoundError("Model gemini-3.8-flash is no longer available")
            return SimpleNamespace(
                id="int_fb",
                model=kwargs["model"],
                output_text="OK",
                steps=[],
            )

    client = SimpleNamespace(aio=SimpleNamespace(interactions=_FallbackInteractions()))
    svc = InteractionsService(
        client=client,
        settings=Settings(
            GEMINI_API_KEY="AIza" + "FakeUnitKey222222222",
            GEMINI_MODEL="gemini-3.8-flash",
            GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        ),
    )

    resolved, warn = await svc.validate_startup_models()
    assert resolved == "gemini-3.5-flash-lite"
    assert warn is not None and "gemini-3.5-flash-lite" in warn
    assert calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


@pytest.mark.asyncio
async def test_interactions_both_models_unavailable_fails_early() -> None:
    class _BothMissingInteractions:
        async def create(self, **kwargs: Any) -> Any:
            raise _NotFoundError(f"Model {kwargs['model']} not found")

    client = SimpleNamespace(aio=SimpleNamespace(interactions=_BothMissingInteractions()))
    svc = InteractionsService(
        client=client,
        settings=Settings(
            GEMINI_API_KEY="AIza" + "FakeUnitKey333333333",
            GEMINI_MODEL="gemini-3.8-flash",
            GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        ),
    )

    with pytest.raises(ConfigurationError, match="Neither GEMINI_MODEL"):
        await svc.validate_startup_models()

    with pytest.raises(GeminiInteractionError) as exc_info:
        await svc.create_interaction(input_text="hello", operation="plan")
    assert exc_info.value.kind == GeminiErrorKind.MODEL_UNAVAILABLE


@pytest.mark.asyncio
async def test_interactions_auth_and_quota_errors_never_retry_fallback_and_redact_key() -> None:
    secret_key = "AIza" + "SecretKeyForRedactionTest999"
    calls: list[str] = []

    class _AuthFailInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs["model"])
            raise _AuthError(f"API_KEY_INVALID for key={secret_key}")

    svc_auth = InteractionsService(
        client=SimpleNamespace(aio=SimpleNamespace(interactions=_AuthFailInteractions())),
        settings=Settings(
            GEMINI_API_KEY=secret_key,
            GEMINI_MODEL="gemini-3.8-flash",
            GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        ),
    )

    with pytest.raises(ConfigurationError) as auth_exc:
        await svc_auth.validate_startup_models()
    assert secret_key not in str(auth_exc.value)
    assert calls == ["gemini-3.8-flash"]

    calls.clear()

    class _QuotaFailInteractions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs["model"])
            raise _QuotaError("RESOURCE_EXHAUSTED: quota exceeded")

    svc_quota = InteractionsService(
        client=SimpleNamespace(aio=SimpleNamespace(interactions=_QuotaFailInteractions())),
        settings=Settings(
            GEMINI_API_KEY=secret_key,
            GEMINI_MODEL="gemini-3.8-flash",
            GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        ),
    )
    with pytest.raises(ConfigurationError, match="quota_exhausted"):
        await svc_quota.create_interaction(input_text="hello", operation="plan")
    assert calls == ["gemini-3.8-flash"]


def test_parse_interaction_response_extracts_queries_text_and_url_citations() -> None:
    text = "Pulsed drip prevents clay ponding. Deficit irrigation during ripening saves water."
    interaction = SimpleNamespace(
        id="int_123",
        model="gemini-3.8-flash",
        output_text=text,
        steps=[
            SimpleNamespace(
                type="google_search_call",
                arguments=SimpleNamespace(queries=["tomato clay pulsed drip extension"]),
            ),
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(
                        type="text",
                        text=text,
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                title="UC ANR Clay Drip Guide",
                                url="https://ucanr.edu/clay-drip",
                                start_index=0,
                                end_index=34,
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                title="FAO Tomato Irrigation",
                                url="https://fao.org/tomato-water",
                                start_index=35,
                                end_index=len(text.encode("utf-8")),
                            ),
                        ],
                    )
                ],
            ),
        ],
    )

    parsed = parse_interaction_response(interaction)
    assert parsed.interaction_id == "int_123"
    assert parsed.model_used == "gemini-3.8-flash"
    assert parsed.output_text == text
    assert parsed.executed_search_queries == ["tomato clay pulsed drip extension"]
    assert parsed.search_step_count == 1
    assert len(parsed.citations) == 2
    assert parsed.citations[0].url == "https://ucanr.edu/clay-drip"
    assert parsed.citations[0].title == "UC ANR Clay Drip Guide"
    assert parsed.citations[0].cited_text == "Pulsed drip prevents clay ponding."
    assert parsed.citations[1].url == "https://fao.org/tomato-water"


def test_classify_gemini_exception_covers_http_and_transient_codes() -> None:
    from agriculture_research.gemini_client import classify_gemini_exception

    class _StatusErr(Exception):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    assert (
        classify_gemini_exception(_StatusErr("forbidden", 403))
        == GeminiErrorKind.AUTH_OR_PERMISSION
    )
    assert (
        classify_gemini_exception(_StatusErr("rate limit", 429)) == GeminiErrorKind.QUOTA_EXHAUSTED
    )
    assert (
        classify_gemini_exception(_StatusErr("model not found", 404))
        == GeminiErrorKind.MODEL_UNAVAILABLE
    )
    assert classify_gemini_exception(_StatusErr("upstream 503", 503)) == GeminiErrorKind.TRANSIENT
    assert (
        classify_gemini_exception(_StatusErr("bad schema", 400)) == GeminiErrorKind.INVALID_REQUEST
    )
    assert (
        classify_gemini_exception(_StatusErr("API key not valid", 400))
        == GeminiErrorKind.AUTH_OR_PERMISSION
    )


def test_build_clean_json_schema_resolves_nested_defs() -> None:
    from pydantic import BaseModel

    from agriculture_research.gemini_client import build_clean_json_schema

    class _Child(BaseModel):
        name: str

    class _Parent(BaseModel):
        items: list[_Child]

    schema = build_clean_json_schema(_Parent)
    assert "$defs" not in schema
    assert "title" not in schema
    assert schema["properties"]["items"]["items"]["type"] == "object"


def test_parse_interaction_response_handles_google_search_result_and_outputs() -> None:
    interaction = SimpleNamespace(
        id="int_out_1",
        model="gemini-3.8-flash",
        output_text=None,
        outputs=[
            SimpleNamespace(
                type="google_search_result",
                result=[
                    SimpleNamespace(
                        url="https://ucanr.edu/tomato-drip",
                        title="UC ANR Drip",
                        rendered_content="Pulsed drip prevents clay ponding.",
                    )
                ],
            ),
            SimpleNamespace(
                type="text",
                text="Pulsed drip prevents clay ponding.",
                annotations=[],
            ),
        ],
    )
    parsed = parse_interaction_response(interaction)
    assert parsed.output_text == "Pulsed drip prevents clay ponding."
    assert len(parsed.citations) == 1
    assert parsed.citations[0].url == "https://ucanr.edu/tomato-drip"
