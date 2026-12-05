"""Isolated Gemini Interactions API provider, model fallback, and citation extraction.

Encapsulates `client.interactions.create(...)` / `client.aio.interactions.create(...)`
so planner, retrieval, synthesis, workflow, and UI layers stay decoupled from raw SDK types.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import logging
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from google import genai
from pydantic import BaseModel

from agriculture_research.config import (
    ConfigurationError,
    Settings,
    get_settings,
    redact_secrets,
)
from agriculture_research.telemetry import get_metrics_recorder, workflow_span

logger = logging.getLogger("agriculture_research.gemini_client")


class GeminiErrorKind(StrEnum):
    """Deterministic classification of Gemini API errors for retry/fallback control."""

    AUTH_OR_PERMISSION = "auth_or_permission"
    QUOTA_EXHAUSTED = "quota_exhausted"
    INVALID_REQUEST = "invalid_request"
    MODEL_UNAVAILABLE = "model_unavailable"
    TRANSIENT = "transient"


class GeminiInteractionError(RuntimeError):
    """Sanitized runtime error raised when an Interactions API call cannot succeed."""

    def __init__(self, message: str, *, kind: GeminiErrorKind, model: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.model = model


@dataclass(frozen=True)
class ParsedUrlCitation:
    """Normalized URL citation extracted from Interactions API model-output annotations."""

    url: str
    title: str | None = None
    start_index: int | None = None
    end_index: int | None = None
    cited_text: str | None = None


@dataclass
class ParsedInteractionResult:
    """Provider-neutral result extracted from a Gemini Interactions API response."""

    interaction_id: str | None = None
    model_used: str = ""
    output_text: str = ""
    executed_search_queries: list[str] = field(default_factory=list)
    citations: list[ParsedUrlCitation] = field(default_factory=list)
    search_step_count: int = 0
    used_fallback_model: bool = False
    fallback_warning: str | None = None


_MODEL_UNAVAILABLE_MARKERS: tuple[str, ...] = (
    "no longer available",
    "not found",
    "is not supported",
    "does not exist",
    "retired",
    "deprecated",
    "unavailable to new users",
    "model_not_found",
)

_AUTH_MARKERS: tuple[str, ...] = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "unauthenticated",
    "permission_denied",
    "permission denied",
    "forbidden",
    "unauthorized",
)

_QUOTA_MARKERS: tuple[str, ...] = (
    "resource_exhausted",
    "quota",
    "rate limit",
    "too many requests",
)

# Process-local cache of validated (key_fingerprint, primary, fallback) -> (resolved_model, warning)
_validated_model_cache: dict[tuple[str, str, str], tuple[str, str | None]] = {}


def clear_model_validation_cache() -> None:
    """Clear cached startup model validation results (used in tests)."""
    _validated_model_cache.clear()


def classify_gemini_exception(exc: Exception) -> GeminiErrorKind:
    """Classify an exception so auth, permission, quota, and bad requests are never retried."""
    cls_name = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    raw_msg = str(exc).lower()

    if isinstance(status_code, int):
        if status_code in (401, 403):
            return GeminiErrorKind.AUTH_OR_PERMISSION
        if status_code == 429:
            return GeminiErrorKind.QUOTA_EXHAUSTED
        if status_code == 404:
            return GeminiErrorKind.MODEL_UNAVAILABLE
        if status_code in (408, 500, 502, 503, 504):
            return GeminiErrorKind.TRANSIENT
        if status_code in (400, 422):
            if any(m in raw_msg for m in _AUTH_MARKERS):
                return GeminiErrorKind.AUTH_OR_PERMISSION
            if any(m in raw_msg for m in _MODEL_UNAVAILABLE_MARKERS):
                return GeminiErrorKind.MODEL_UNAVAILABLE
            return GeminiErrorKind.INVALID_REQUEST

    if "authentication" in cls_name or "permissiondenied" in cls_name:
        return GeminiErrorKind.AUTH_OR_PERMISSION
    if "ratelimit" in cls_name:
        return GeminiErrorKind.QUOTA_EXHAUSTED
    if "notfound" in cls_name:
        return GeminiErrorKind.MODEL_UNAVAILABLE
    if "badrequest" in cls_name or "unprocessable" in cls_name:
        if any(m in raw_msg for m in _AUTH_MARKERS):
            return GeminiErrorKind.AUTH_OR_PERMISSION
        if any(m in raw_msg for m in _MODEL_UNAVAILABLE_MARKERS):
            return GeminiErrorKind.MODEL_UNAVAILABLE
        return GeminiErrorKind.INVALID_REQUEST
    if any(t in cls_name for t in ("timeout", "connection", "internalserver")):
        return GeminiErrorKind.TRANSIENT

    if any(m in raw_msg for m in _AUTH_MARKERS):
        return GeminiErrorKind.AUTH_OR_PERMISSION
    if any(m in raw_msg for m in _QUOTA_MARKERS):
        return GeminiErrorKind.QUOTA_EXHAUSTED
    if any(m in raw_msg for m in _MODEL_UNAVAILABLE_MARKERS):
        return GeminiErrorKind.MODEL_UNAVAILABLE
    if any(t in raw_msg for t in ("503", "502", "504", "timed out", "temporarily unavailable")):
        return GeminiErrorKind.TRANSIENT

    return GeminiErrorKind.INVALID_REQUEST


def is_fallback_eligible(kind: GeminiErrorKind) -> bool:
    """Return True only when retrying with GEMINI_FALLBACK_MODEL is appropriate."""
    return kind in {GeminiErrorKind.MODEL_UNAVAILABLE, GeminiErrorKind.TRANSIENT}


def build_clean_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate an inline JSON Schema compatible with Interactions `response_format`."""
    raw_schema = copy.deepcopy(model_cls.model_json_schema())
    defs = raw_schema.pop("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_path = str(node["$ref"])
                ref_name = ref_path.rsplit("/", maxsplit=1)[-1]
                if ref_name in defs:
                    return _resolve(copy.deepcopy(defs[ref_name]))
            cleaned: dict[str, Any] = {}
            for k, v in node.items():
                if k in {"title", "$defs", "additionalProperties"}:
                    continue
                cleaned[k] = _resolve(v)
            return cleaned
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    resolved = _resolve(raw_schema)
    return resolved if isinstance(resolved, dict) else {}


def _slice_attributed_segment(
    text: str,
    start_byte: int | None,
    end_byte: int | None,
) -> str | None:
    """Extract attributed text segment from UTF-8 byte indices and expand to clean clause."""
    if not text:
        return None
    encoded = text.encode("utf-8")
    total = len(encoded)
    if start_byte is not None and end_byte is not None and 0 <= start_byte < end_byte <= total:
        raw_seg = encoded[start_byte:end_byte].decode("utf-8", errors="ignore").strip()
        if len(raw_seg) >= 24:
            return " ".join(raw_seg.split())
        # Expand to enclosing sentence if byte span only covers a trailing word/marker
        char_prefix = encoded[:start_byte].decode("utf-8", errors="ignore")
        char_pos = len(char_prefix)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        cursor = 0
        for sent in sentences:
            idx = text.find(sent, cursor)
            if idx != -1:
                if idx <= char_pos <= idx + len(sent) + 2:
                    return " ".join(sent.split())
                cursor = idx + len(sent)
        if raw_seg:
            return " ".join(raw_seg.split())
    return None


def parse_interaction_response(
    interaction: Any,
    *,
    model_used: str = "",
) -> ParsedInteractionResult:
    """Extract output_text, executed Google Search queries, and URL citations from Interaction."""
    interaction_id = getattr(interaction, "id", None)
    resolved_model = str(getattr(interaction, "model", None) or model_used or "")

    # 1. Extract steps (or outputs if provided by custom test doubles)
    raw_steps = getattr(interaction, "steps", None) or getattr(interaction, "outputs", None) or []

    executed_queries: list[str] = []
    citations: list[ParsedUrlCitation] = []
    text_chunks: list[str] = []
    search_step_count = 0

    def _add_query(q: Any) -> None:
        if isinstance(q, str) and q.strip() and q.strip() not in executed_queries:
            executed_queries.append(q.strip())

    def _collect_annotations_from_text_item(content_item: Any) -> None:
        item_text = str(getattr(content_item, "text", None) or "")
        if item_text:
            text_chunks.append(item_text)
        raw_anns = getattr(content_item, "annotations", None) or []
        if not isinstance(raw_anns, list):
            return
        for ann in raw_anns:
            ann_type = getattr(ann, "type", None) or (
                ann.get("type") if isinstance(ann, dict) else None
            )
            url = getattr(ann, "url", None) or (ann.get("url") if isinstance(ann, dict) else None)
            if not url or (ann_type and str(ann_type) != "url_citation"):
                continue
            title = getattr(ann, "title", None) or (
                ann.get("title") if isinstance(ann, dict) else None
            )
            s_idx = getattr(ann, "start_index", None)
            if s_idx is None and isinstance(ann, dict):
                s_idx = ann.get("start_index")
            e_idx = getattr(ann, "end_index", None)
            if e_idx is None and isinstance(ann, dict):
                e_idx = ann.get("end_index")

            cited_seg = _slice_attributed_segment(
                item_text,
                int(s_idx) if isinstance(s_idx, int) else None,
                int(e_idx) if isinstance(e_idx, int) else None,
            )
            citations.append(
                ParsedUrlCitation(
                    url=str(url).strip(),
                    title=str(title).strip() if title and str(title).strip() else None,
                    start_index=int(s_idx) if isinstance(s_idx, int) else None,
                    end_index=int(e_idx) if isinstance(e_idx, int) else None,
                    cited_text=cited_seg,
                )
            )

    if isinstance(raw_steps, list):
        for step in raw_steps:
            step_type = getattr(step, "type", None) or (
                step.get("type") if isinstance(step, dict) else None
            )

            if step_type == "google_search_call":
                search_step_count += 1
                args_obj = getattr(step, "arguments", None) or (
                    step.get("arguments") if isinstance(step, dict) else None
                )
                queries = getattr(args_obj, "queries", None) or (
                    args_obj.get("queries") if isinstance(args_obj, dict) else None
                )
                if isinstance(queries, list):
                    for q in queries:
                        _add_query(q)
                single_q = getattr(args_obj, "query", None) or (
                    args_obj.get("query") if isinstance(args_obj, dict) else None
                )
                if single_q:
                    _add_query(single_q)

            elif step_type == "google_search_result":
                results_list = getattr(step, "result", None) or (
                    step.get("result") if isinstance(step, dict) else None
                )
                if isinstance(results_list, list):
                    for res_item in results_list:
                        r_url = getattr(res_item, "url", None) or (
                            res_item.get("url") if isinstance(res_item, dict) else None
                        )
                        r_title = getattr(res_item, "title", None) or (
                            res_item.get("title") if isinstance(res_item, dict) else None
                        )
                        r_snip = getattr(res_item, "rendered_content", None) or (
                            res_item.get("rendered_content") if isinstance(res_item, dict) else None
                        )
                        if r_url and str(r_url).strip():
                            citations.append(
                                ParsedUrlCitation(
                                    url=str(r_url).strip(),
                                    title=str(r_title).strip() if r_title else None,
                                    cited_text=str(r_snip).strip() if r_snip else None,
                                )
                            )

            elif step_type == "model_output":
                contents = getattr(step, "content", None) or (
                    step.get("content") if isinstance(step, dict) else None
                )
                if isinstance(contents, list):
                    for c_item in contents:
                        c_type = getattr(c_item, "type", None) or (
                            c_item.get("type") if isinstance(c_item, dict) else None
                        )
                        if c_type in (None, "text"):
                            _collect_annotations_from_text_item(c_item)

            elif step_type == "text":
                # Direct TextContent item when inspecting `outputs` array style
                _collect_annotations_from_text_item(step)

    direct_output_text = getattr(interaction, "output_text", None)
    final_text = (
        str(direct_output_text).strip()
        if direct_output_text is not None and str(direct_output_text).strip()
        else "\n".join(t.strip() for t in text_chunks if t.strip()).strip()
    )

    return ParsedInteractionResult(
        interaction_id=str(interaction_id) if interaction_id else None,
        model_used=resolved_model,
        output_text=final_text,
        executed_search_queries=executed_queries,
        citations=citations,
        search_step_count=search_step_count,
    )


class InteractionsService:
    """Provider service executing Gemini Interactions API calls with safe model fallback."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client
        self._active_model_override: str | None = None

    def _known_secrets(self) -> tuple[str, ...]:
        key = self._settings.resolved_api_key()
        return (key,) if key else ()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._settings.resolved_api_key()
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured; cannot execute live Gemini Interactions calls."
            )
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def _invoke_create(self, client: Any, **kwargs: Any) -> Any:
        """Invoke async `aio.interactions.create` or sync/mock `interactions.create`."""
        aio_obj = getattr(client, "aio", None)
        if aio_obj is not None and hasattr(aio_obj, "interactions"):
            coro_or_val = aio_obj.interactions.create(**kwargs)
            return await coro_or_val if inspect.isawaitable(coro_or_val) else coro_or_val

        interactions_obj = getattr(client, "interactions", None)
        if interactions_obj is not None and hasattr(interactions_obj, "create"):
            res = interactions_obj.create(**kwargs)
            return await res if inspect.isawaitable(res) else res

        raise ConfigurationError("Configured GenAI client does not support `interactions.create`.")

    def _candidate_models(self) -> list[str]:
        primary = self._active_model_override or self._settings.gemini_model
        models = [primary]
        fallback = self._settings.gemini_fallback_model
        if fallback and fallback not in models:
            models.append(fallback)
        return models

    async def validate_startup_models(self) -> tuple[str, str | None]:
        """Validate in live mode that GEMINI_MODEL (or GEMINI_FALLBACK_MODEL) is usable.

        Fails early with a clear, secret-redacted ConfigurationError if credentials fail
        or if neither primary nor fallback model is available.
        """
        client = self._get_client()
        secrets = self._known_secrets()
        primary = self._settings.gemini_model
        fallback = self._settings.gemini_fallback_model

        # Cache only when using real default client (not per-test injected mock clients)
        cache_key: tuple[str, str, str] | None = None
        if self._client is None and secrets:
            fp = hashlib.sha256(secrets[0].encode("utf-8")).hexdigest()[:16]
            cache_key = (fp, primary, fallback)
            if cache_key in _validated_model_cache:
                resolved_model, cached_warn = _validated_model_cache[cache_key]
                self._active_model_override = resolved_model
                return resolved_model, cached_warn

        primary_err_msg = ""
        try:
            with workflow_span(
                "agriculture_research.gemini.generate",
                attributes={
                    "workflow.stage": "gemini_call",
                    "gen_ai.operation": "validate_model",
                    "gen_ai.request.model": primary,
                    "research.mode": "live",
                },
            ):
                await self._invoke_create(
                    client,
                    model=primary,
                    input="Reply with OK.",
                    generation_config={"max_output_tokens": 8, "temperature": 0.0},
                )
            self._active_model_override = primary
            if cache_key is not None:
                _validated_model_cache[cache_key] = (primary, None)
            return primary, None
        except Exception as exc:
            kind = classify_gemini_exception(exc)
            primary_err_msg = redact_secrets(str(exc), secrets)
            if not is_fallback_eligible(kind) or not fallback or fallback == primary:
                raise ConfigurationError(
                    f"Live Gemini validation failed on model '{primary}' ({kind.value}): "
                    f"{primary_err_msg}"
                ) from exc

        # Primary was unavailable or transiently unreachable; validate fallback model
        try:
            with workflow_span(
                "agriculture_research.gemini.generate",
                attributes={
                    "workflow.stage": "gemini_call",
                    "gen_ai.operation": "validate_fallback_model",
                    "gen_ai.request.model": fallback,
                    "research.mode": "live",
                },
            ):
                await self._invoke_create(
                    client,
                    model=fallback,
                    input="Reply with OK.",
                    generation_config={"max_output_tokens": 8, "temperature": 0.0},
                )
            self._active_model_override = fallback
            warn_msg = (
                f"Primary Gemini model '{primary}' was unavailable ({primary_err_msg}); "
                f"switched live session to fallback model '{fallback}'."
            )
            logger.warning(
                warn_msg,
                extra={
                    "structured_data": {
                        "primary_model": primary,
                        "fallback_model": fallback,
                    }
                },
            )
            if cache_key is not None:
                _validated_model_cache[cache_key] = (fallback, warn_msg)
            return fallback, warn_msg
        except Exception as fb_exc:
            fb_kind = classify_gemini_exception(fb_exc)
            fb_err_msg = redact_secrets(str(fb_exc), secrets)
            raise ConfigurationError(
                f"Neither GEMINI_MODEL ('{primary}') nor GEMINI_FALLBACK_MODEL ('{fallback}') "
                f"is usable in live mode. Primary error: {primary_err_msg} | "
                f"Fallback error ({fb_kind.value}): {fb_err_msg}. "
                "Update GEMINI_MODEL in your environment/.env or run in '--mode demo'."
            ) from fb_exc

    async def create_interaction(
        self,
        *,
        input_text: str,
        operation: str,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        use_google_search: bool = False,
        temperature: float = 0.1,
    ) -> ParsedInteractionResult:
        """Execute an Interactions API request with error classification and model fallback."""
        client = self._get_client()
        secrets = self._known_secrets()
        candidates = self._candidate_models()

        kwargs: dict[str, Any] = {
            "input": input_text,
            "generation_config": {"temperature": temperature},
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": build_clean_json_schema(response_schema),
            }
        if use_google_search:
            kwargs["tools"] = [{"type": "google_search"}]

        span_name = (
            "agriculture_research.google_search_grounding"
            if use_google_search
            else "agriculture_research.gemini.generate"
        )
        stage_label = "google_search_grounding" if use_google_search else "gemini_call"

        primary_failure_note: str | None = None

        for idx, model_name in enumerate(candidates):
            call_t0 = time.perf_counter()
            try:
                with workflow_span(
                    span_name,
                    attributes={
                        "workflow.stage": stage_label,
                        "gen_ai.operation": operation,
                        "gen_ai.request.model": model_name,
                        "research.mode": "live",
                    },
                ) as span:
                    raw_interaction = await self._invoke_create(
                        client,
                        model=model_name,
                        **kwargs,
                    )
                    parsed = parse_interaction_response(
                        raw_interaction,
                        model_used=model_name,
                    )
                    if use_google_search:
                        span.set_attribute("research.source_count", len(parsed.citations))
                    if idx > 0:
                        parsed.used_fallback_model = True
                        parsed.fallback_warning = (
                            f"Primary model '{candidates[0]}' failed ({primary_failure_note}); "
                            f"succeeded with fallback model '{model_name}'."
                        )
                        self._active_model_override = model_name
                    get_metrics_recorder().record_gemini_duration(
                        duration_seconds=max(0.0, time.perf_counter() - call_t0),
                        stage=stage_label,
                        status="ok",
                        surface=self._settings.agri_execution_surface,
                    )
                    return parsed
            except Exception as exc:
                get_metrics_recorder().record_gemini_duration(
                    duration_seconds=max(0.0, time.perf_counter() - call_t0),
                    stage=stage_label,
                    status="error",
                    surface=self._settings.agri_execution_surface,
                )
                kind = classify_gemini_exception(exc)
                safe_msg = redact_secrets(str(exc), secrets)
                logger.warning(
                    "Gemini Interactions call failed",
                    extra={
                        "structured_data": {
                            "operation": operation,
                            "model": model_name,
                            "error_kind": kind.value,
                            "error": safe_msg,
                        }
                    },
                )
                can_retry_next = idx + 1 < len(candidates) and is_fallback_eligible(kind)
                if can_retry_next:
                    primary_failure_note = f"{kind.value}: {safe_msg}"
                    continue

                if kind in {GeminiErrorKind.AUTH_OR_PERMISSION, GeminiErrorKind.QUOTA_EXHAUSTED}:
                    raise ConfigurationError(
                        f"Gemini API {kind.value} error on model '{model_name}': {safe_msg}"
                    ) from exc

                if idx > 0 and primary_failure_note:
                    raise GeminiInteractionError(
                        f"Both primary model '{candidates[0]}' ({primary_failure_note}) and "
                        f"fallback model '{model_name}' ({kind.value}: {safe_msg}) failed.",
                        kind=kind,
                        model=model_name,
                    ) from exc

                raise GeminiInteractionError(
                    f"Gemini Interactions call failed on model '{model_name}' "
                    f"({kind.value}): {safe_msg}",
                    kind=kind,
                    model=model_name,
                ) from exc

        raise GeminiInteractionError(
            "No Gemini models configured for Interactions API execution.",
            kind=GeminiErrorKind.INVALID_REQUEST,
        )
