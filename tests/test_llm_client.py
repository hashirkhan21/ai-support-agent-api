"""LLM client retry behaviour, with HTTP faked (no network, no API key)."""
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
