"""Google Gemini (`google-genai`) client wrapper with structured output and retry handling."""

from __future__ import annotations

import logging
import re
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from backend.app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class MissingGeminiAPIKeyError(RuntimeError):
    """Raised when Gemini generation is invoked without a configured GEMINI_API_KEY."""


class GeminiQuotaExceededError(RuntimeError):
    """Raised when Gemini daily free-tier quota is exhausted (non-retryable)."""


def _is_daily_quota_error(exc: BaseException) -> bool:
    """Return True when a 429 error indicates daily quota exhaustion rather than transient RPM/TPM."""
    if not (isinstance(exc, genai_errors.APIError) and exc.code == 429):
        return False
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("perday", "per day", "generaterequestsperday")
    )


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Retry transient rate-limit (429) or server (5xx) errors, but fail fast on daily quota."""
    if _is_daily_quota_error(exc):
        return False
    if isinstance(exc, genai_errors.APIError):
        return exc.code in {429, 500, 502, 503, 504}
    return False


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


class GeminiClient:
    """Thin wrapper around `google.genai.Client` for V2 agents and E1-E4 baselines."""

    def __init__(self, api_key: str | None = None) -> None:
        settings = get_settings()
        resolved_key = api_key if api_key is not None else settings.gemini_api_key
        self.api_key = resolved_key.strip() if resolved_key else ""
        self._client: genai.Client | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise MissingGeminiAPIKeyError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in `.env` "
                "(see `.env.example`) to run Gemini-powered agents and baselines."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=120_000),
            )
        return self._client

    @staticmethod
    def _build_config(
        system_instruction: str,
        temperature: float = 0.0,
        response_schema: type[BaseModel] | None = None,
        thinking_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> types.GenerateContentConfig:
        thinking_cfg = None
        if thinking_level:
            thinking_cfg = types.ThinkingConfig(thinking_level=thinking_level.upper())

        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json" if response_schema is not None else None,
            response_schema=response_schema,
            thinking_config=thinking_cfg,
            max_output_tokens=max_output_tokens,
        )

    @retry(
        retry=retry_if_exception(_is_retryable_gemini_error),
        wait=wait_exponential_jitter(initial=3, max=45, jitter=2),
        stop=stop_after_attempt(6),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_generate(
        self,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        client = self._get_client()
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            if _is_daily_quota_error(exc):
                raise GeminiQuotaExceededError(
                    f"Daily free-tier quota exceeded for model '{model}'. "
                    "Wait for the daily reset or use a Gemini project with available quota for this model."
                ) from exc
            raise

    def _generate_with_thinking_fallback(
        self,
        model: str,
        system_instruction: str,
        user_prompt: str,
        temperature: float,
        response_schema: type[BaseModel] | None,
        thinking_level: str | None,
        max_output_tokens: int | None,
    ) -> types.GenerateContentResponse:
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
            response_schema=response_schema,
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
        )
        try:
            return self._call_generate(model=model, contents=user_prompt, config=config)
        except genai_errors.APIError as exc:
            if exc.code == 400 and thinking_level:
                logger.warning(
                    "Model '%s' rejected thinking_level='%s' (%s); retrying without thinking_config.",
                    model,
                    thinking_level,
                    exc.message,
                )
                fallback_cfg = self._build_config(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    response_schema=response_schema,
                    thinking_level=None,
                    max_output_tokens=max_output_tokens,
                )
                return self._call_generate(model=model, contents=user_prompt, config=fallback_cfg)
            raise

    def generate_structured(
        self,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float = 0.0,
        thinking_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> T:
        """Generate a response validated directly against a Pydantic `response_schema`."""
        last_exc: ValidationError | None = None
        for attempt in range(3):
            attempt_temp = temperature if attempt == 0 else max(temperature, 0.2)
            response = self._generate_with_thinking_fallback(
                model=model,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
                temperature=attempt_temp,
                response_schema=response_schema,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
            )
            try:
                if isinstance(response.parsed, response_schema):
                    return response.parsed
                if response.parsed is not None:
                    return response_schema.model_validate(response.parsed)

                raw_text = response.text or ""
                return response_schema.model_validate_json(_strip_json_fences(raw_text))
            except ValidationError as exc:
                last_exc = exc
                logger.warning(
                    "Model '%s' returned malformed %s JSON on attempt %d/3 (%s); retrying.",
                    model,
                    response_schema.__name__,
                    attempt + 1,
                    exc,
                )
        assert last_exc is not None
        raise last_exc

    def generate_text(
        self,
        model: str,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        thinking_level: str | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate plain-text / Markdown output from a Gemini model."""
        response = self._generate_with_thinking_fallback(
            model=model,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=temperature,
            response_schema=None,
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
        )
        return (response.text or "").strip()
