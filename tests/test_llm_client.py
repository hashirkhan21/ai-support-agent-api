"""LLM client retry behaviour, with HTTP faked (no network, no API key)."""
from datetime import UTC

import httpx
import pytest

from app.llm import LLMClient, LLMConfig, LLMError, extract_json


def _resp(status: int, body: dict | None = None, headers: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example/v1/messages")
    return httpx.Response(status, json=body or {}, headers=headers or {}, request=req)


def _client(monkeypatch, replies, max_retries=2):
    calls, sleeps = [], []

    def fake_post(url, **kwargs):
        calls.append(url)
        r = replies[min(len(calls), len(replies)) - 1]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(httpx, "post", fake_post)
    c = LLMClient(LLMConfig(provider="anthropic", model="m", api_key="k", max_retries=max_retries))
    c._sleep = sleeps.append
    return c, calls, sleeps


OK = {"content": [{"type": "text", "text": "hello"}]}


def test_rate_limit_is_retried_and_retry_after_honoured(monkeypatch):
    c, calls, sleeps = _client(monkeypatch, [_resp(429, headers={"retry-after": "3"}), _resp(200, OK)])
    assert c.complete("s", "u") == "hello"
    assert len(calls) == 2 and sleeps == [3.0]


def test_server_errors_and_timeouts_are_retried(monkeypatch):
    c, calls, _ = _client(monkeypatch, [_resp(529), httpx.ReadTimeout("slow"), _resp(200, OK)])
    assert c.complete("s", "u") == "hello"
    assert len(calls) == 3


def test_bad_key_fails_at_once(monkeypatch):
    c, calls, sleeps = _client(monkeypatch, [_resp(401, {"error": "invalid x-api-key"})])
    with pytest.raises(LLMError, match="HTTP 401"):
        c.complete("s", "u")
    assert len(calls) == 1 and sleeps == []


def test_gives_up_without_a_final_sleep(monkeypatch):
    c, calls, sleeps = _client(monkeypatch, [_resp(503)], max_retries=2)
    with pytest.raises(LLMError, match="3 attempts"):
        c.complete("s", "u")
    assert len(calls) == 3 and len(sleeps) == 2


def test_unexpected_response_shape_is_an_llm_error(monkeypatch):
    c, _, _ = _client(monkeypatch, [_resp(200, {"unexpected": True})])
    with pytest.raises(LLMError, match="unexpected response shape"):
        c.complete("s", "u")


def test_unknown_provider_is_rejected_early():
    with pytest.raises(LLMError, match="LLM_PROVIDER"):
        LLMClient(LLMConfig(provider="gemini", model="m"))


@pytest.mark.parametrize("reply, expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": {"b": 2}}\n```', {"a": {"b": 2}}),
    ('Here is the JSON: {"a": 1} Let me know if you need {more}.', {"a": 1}),
    ('Using {placeholder} syntax: {"a": [1, 2]}', {"a": [1, 2]}),
])
def test_extract_json_ignores_text_and_braces_around_the_object(reply, expected):
    assert extract_json(reply) == expected


@pytest.mark.parametrize("reply", ["no json here", '{"a": 1', "{not: json}"])
def test_extract_json_still_reports_a_reply_without_an_object(reply):
    with pytest.raises(LLMError):
        extract_json(reply)


def test_settings_are_trimmed_and_checked_in_a_helpful_order(monkeypatch):
    import pytest as _pytest

    from app.llm import LLMClient, LLMError

    monkeypatch.setenv("LLM_PROVIDER", " Anthropic ")
    monkeypatch.setenv("LLM_MODEL", " claude-x ")
    monkeypatch.setenv("LLM_API_KEY", " k ")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    c = LLMClient()
    assert (c.config.provider, c.config.model, c.config.api_key) == ("anthropic", "claude-x", "k")

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_MODEL")
    with _pytest.raises(LLMError, match="LLM_PROVIDER must be"):
        LLMClient()  # names the wrong provider, not the missing model

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-x")
    monkeypatch.delenv("LLM_API_KEY")
    with _pytest.raises(LLMError, match="Set LLM_API_KEY"):
        LLMClient()
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    assert LLMClient().config.base_url  # a local server may run without a key


def test_retry_after_reads_seconds_and_dates_and_ignores_bad_values():
    from datetime import datetime, timedelta
    from email.utils import format_datetime

    import httpx

    from app.llm import _retry_after

    def wait(value):
        return _retry_after(httpx.Response(429, headers={"retry-after": value}))

    assert wait("12") == 12
    assert wait("999") == 30
    soon = format_datetime(datetime.now(UTC) + timedelta(seconds=20), usegmt=True)
    assert 15 <= wait(soon) <= 20
    for bad in ["", "soon", "-5", "0", "nan", "inf", "Mon, 01 Jan 2001 00:00:00 GMT"]:
        assert wait(bad) is None, bad


def test_extract_json_forgives_a_trailing_comma():
    import pytest

    from app.llm import LLMError, extract_json

    assert extract_json('{"a": 1, "b": [1, 2,],}') == {"a": 1, "b": [1, 2]}
    with pytest.raises(LLMError):
        extract_json('{"a": }')
