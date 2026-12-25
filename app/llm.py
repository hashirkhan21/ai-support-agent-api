"""Minimal LLM client with three backends.

- ``anthropic``: Anthropic Messages API
- ``openai``: any OpenAI-compatible Chat Completions endpoint (OpenAI, Groq,
  Together, a local Ollama or vLLM server, ...)
- ``offline``: no network; callers fall back to their rule-based logic

Configure with environment variables:
    LLM_PROVIDER   anthropic | openai | offline (default: offline)
    LLM_MODEL      model name your provider offers (required for real providers)
    LLM_API_KEY    API key (not needed for a local server)
    LLM_BASE_URL   optional base URL for OpenAI-compatible servers
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx


class LLMError(RuntimeError):
    pass


@dataclass
class LLMConfig:
    provider: str = "offline"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    timeout: float = 60.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> LLMConfig:
        return cls(
            provider=(os.getenv("LLM_PROVIDER", "").strip() or "offline").lower(),
            model=os.getenv("LLM_MODEL", "").strip(),
            api_key=os.getenv("LLM_API_KEY", "").strip(),
            base_url=os.getenv("LLM_BASE_URL", "").strip(),
        )

    @property
    def is_offline(self) -> bool:
        return self.provider == "offline"


class LLMClient:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()
        # Checked in this order so the message names the first thing to fix.
        if self.config.provider not in ("offline", "anthropic", "openai"):
            raise LLMError(f"LLM_PROVIDER must be offline, anthropic or openai, not {self.config.provider!r}")
        if not self.config.is_offline and not self.config.model:
            raise LLMError("Set LLM_MODEL to a model your provider offers.")
        if not self.config.is_offline and not self.config.api_key and not self.config.base_url:
            # A local OpenAI-compatible server (LLM_BASE_URL) may not need a key; the hosted APIs do.
            raise LLMError(f"Set LLM_API_KEY for LLM_PROVIDER={self.config.provider}.")
        self._sleep = time.sleep

    @property
    def is_offline(self) -> bool:
        return self.config.is_offline

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        """Call the model. Retries only errors that can pass on their own.

        Network errors, timeouts, 429 and 5xx are retried with backoff (a numeric
        Retry-After header is honoured, capped at 30 s). Any other 4xx, such as a
        bad key or an unknown model, fails at once: retrying cannot fix it.
        """
        if self.is_offline:
            raise LLMError("offline backend has no model; use the rule-based fallback")
        call = {"anthropic": self._anthropic, "openai": self._openai}.get(self.config.provider)
        if call is None:
            raise LLMError(f"unknown provider {self.config.provider!r}")
        last: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return call(system, user, max_tokens)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status != 429 and status < 500:
                    raise LLMError(f"{self.config.provider} returned HTTP {status}: {exc.response.text[:200]}") from exc
                last = exc
                delay = _retry_after(exc.response) or 1.5 * (attempt + 1)
            except httpx.TransportError as exc:
                last = exc
                delay = 1.5 * (attempt + 1)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMError(f"unexpected response shape from {self.config.provider}: {exc!r}") from exc
            if attempt < self.config.max_retries:
                self._sleep(delay)
        raise LLMError(f"LLM call failed after {self.config.max_retries + 1} attempts: {last}")

    def complete_json(self, system: str, user: str, max_tokens: int = 1024) -> dict:
        text = self.complete(system, user, max_tokens)
        return extract_json(text)

    def _anthropic(self, system: str, user: str, max_tokens: int) -> str:
        url = (self.config.base_url or "https://api.anthropic.com") + "/v1/messages"
        resp = httpx.post(
            url,
            timeout=self.config.timeout,
            headers={
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.config.model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        resp.raise_for_status()
        blocks = resp.json()["content"]
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    def _openai(self, system: str, user: str, max_tokens: int) -> str:
        base = self.config.base_url or "https://api.openai.com/v1"
        headers = {"content-type": "application/json"}
        if self.config.api_key:
            headers["authorization"] = f"Bearer {self.config.api_key}"
        resp = httpx.post(
            base.rstrip("/") + "/chat/completions",
            timeout=self.config.timeout,
            headers=headers,
            json={
                "model": self.config.model,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def _retry_after(resp: httpx.Response) -> float | None:
    """Seconds to wait from Retry-After ("30" or an HTTP date), capped at 30 s.

    None when the header is missing or unusable (negative, "nan", a date already past),
    so the caller falls back to its own backoff instead of sleeping a bad value.
    """
    value = resp.headers.get("retry-after", "").strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, 30.0)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences and text around it).

    Models often add a sentence before or after the object ("Here is the JSON: {...} Let me know if...").
    Each "{" is tried in turn and the object that starts there is decoded on its own, so braces in the
    surrounding text do not spoil it.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    decoder, error = json.JSONDecoder(), None
    pos = candidate.find("{")
    if pos == -1:
        raise LLMError("model reply contained no JSON object")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(candidate, pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            error = error or exc
        pos = candidate.find("{", pos + 1)
    # A trailing comma ('{"a": 1,}') is the most common slip in model-written JSON: try once without it.
    relaxed = re.sub(r",(\s*[}\]])", r"\1", candidate)
    if relaxed != candidate:
        try:
            return extract_json(relaxed)
        except LLMError:
            pass
    raise LLMError(f"model reply was not valid JSON: {error}")
