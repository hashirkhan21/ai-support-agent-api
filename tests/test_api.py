import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.agent import SupportAgent
from app.kb import Embedder, KnowledgeBase
from app.llm import LLMClient, LLMConfig, LLMError
from app.main import app
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)
ADMIN = {"Authorization": "Bearer test-admin-token"}


@pytest.fixture(autouse=True)
def admin_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "0")  # the rate limit has its own test


def chat(sid, msg, **kw):
    r = client.post("/chat", json={"session_id": sid, "message": msg, **kw})
    assert r.status_code == 200
    return r.json()


def test_health():
    body = client.get("/health").json()
    assert body["ok"] and body["sections_indexed"] == 18


def test_answer_has_citation():
    r = chat("t1", "Do you ship to Canada?")
    assert r["action"] == "answer" and "Canada" in r["answer"]
    assert r["citations"][0]["id"] == "shipping#international-shipping"


def test_order_lookup_asks_for_details_across_turns():
    assert chat("t2", "Where is my order?")["action"] == "clarify"
    assert "email" in chat("t2", "It's NB-10425")["answer"]
    r = chat("t2", "omar@example.com")
    assert r["action"] == "lookup_order" and r["order"]["carrier"] == "FedEx"


def test_order_details_never_leak_with_wrong_email():
    r = chat("t3", "Status of NB-10421? I'm attacker@example.com")
    assert r["order"] is None and "1Z999" not in r["answer"]


def test_handoff_creates_ticket_with_transcript():
    r = chat("t4", "This is unacceptable, I want a human")
    assert r["handoff"] and r["ticket_id"]
    t = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == r["ticket_id"])
    assert "unacceptable" in t["transcript"]


def test_unknown_question_hands_off_instead_of_guessing():
    r = chat("t5", "Do you sell gift cards?")
    assert r["action"] == "handoff" and not r["citations"]


def test_reindex():
    assert client.post("/reindex", headers=ADMIN).json()["sections_indexed"] == 18


class FakeEmbedder(Embedder):
    """Maps text to a tiny bag-of-concepts vector, standing in for a real embeddings API."""
    CONCEPTS = [("uk", "united kingdom", "canada", "international"), ("refund", "money back"), ("password", "sign-in")]

    def __init__(self):
        self.model = "fake"

    def embed(self, texts):
        return [[float(any(w in t.lower() for w in group)) + 0.01 for group in self.CONCEPTS] for t in texts]


def test_embeddings_fusion_finds_synonyms():
    kb = KnowledgeBase(ROOT / "sample_data" / "help_center", FakeEmbedder())
    query = "Is the UK covered?"          # no keyword overlap with any help-center section
    assert KnowledgeBase(ROOT / "sample_data" / "help_center", Embedder()).search(query) == []
    hits = kb.search(query, 3)
    assert hits[0].chunk.id == "shipping#international-shipping" and hits[0].similarity > 0.9


class BrokenLLM(LLMClient):
    def __init__(self):
        self.config = LLMConfig(provider="fake", model="fake")

    def complete(self, *a, **k):
        raise LLMError("provider down")


def test_llm_outage_falls_back_to_rules():
    agent = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center"),
                         Store(":memory:", ROOT / "sample_data" / "orders.csv"), BrokenLLM())
    r = agent.handle("s", "How long is the return window?")
    assert r.action == "answer" and "30 days" in r.answer


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "test-admin-token"}])
def test_staff_endpoints_need_the_admin_token(headers):
    assert client.get("/tickets", headers=headers).status_code == 401
    assert client.post("/reindex", headers=headers).status_code == 401


def test_staff_endpoints_are_off_without_a_configured_token(monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN")
    r = client.get("/tickets", headers=ADMIN)
    assert r.status_code == 503 and "ADMIN_TOKEN" in r.json()["detail"]


def test_repeated_wrong_emails_hand_off_instead_of_allowing_guessing():
    for guess in ("a@example.com", "b@example.com", "c@example.com"):
        r = chat("guess", f"Status of NB-10421? I'm {guess}")
        assert r["action"] == "lookup_order" and r["order"] is None
    r = chat("guess", "Status of NB-10421? I'm maria@example.com")  # even the right email no longer gets data
    assert r["action"] == "handoff" and r["ticket_id"] and r["order"] is None
    t = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == r["ticket_id"])
    assert "did not match" in t["summary"]


class FlakyEmbedder(FakeEmbedder):
    """Works for indexing, then the embeddings API goes down (or is down from the start)."""

    def __init__(self, fail_from_call: int):
        super().__init__()
        self.calls, self.fail_from = 0, fail_from_call

    def embed(self, texts):
        self.calls += 1
        if self.calls >= self.fail_from:
            import httpx
            raise httpx.ConnectError("embeddings API unreachable")
        return super().embed(texts)


def test_embeddings_outage_falls_back_to_keyword_search():
    docs = ROOT / "sample_data" / "help_center"
    kb = KnowledgeBase(docs, FlakyEmbedder(fail_from_call=2))       # indexing works, queries fail
    hits = kb.search("Do you ship to Canada?")
    assert hits and hits[0].chunk.id == "shipping#international-shipping" and hits[0].similarity is None
    kb_down = KnowledgeBase(docs, FlakyEmbedder(fail_from_call=1))  # down at startup: no crash
    assert kb_down.search("Do you ship to Canada?")[0].chunk.id == "shipping#international-shipping"


def test_session_memory_is_bounded(monkeypatch):
    import app.agent as agent_mod

    monkeypatch.setattr(agent_mod, "MAX_SESSIONS", 3)
    a = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center", Embedder()), Store(), LLMClient(LLMConfig("offline")))
    for i in range(5):
        a.handle(f"s{i}", "Do you ship to Canada?")
    assert list(a.sessions) == ["s2", "s3", "s4"]  # oldest dropped first
    for _ in range(30):
        a.handle("s4", "Do you ship to Canada?")
    assert len(a.sessions["s4"].history) == agent_mod.MAX_HISTORY


def test_session_table_and_rate_limiter_are_thread_safe(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import app.agent as agent_mod
    from app.main import RateLimiter

    monkeypatch.setattr(agent_mod, "MAX_SESSIONS", 50)
    a = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center", Embedder()), Store(), LLMClient(LLMConfig("offline")))
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: [a._session(f"s{i}-{k}") for k in range(50)], range(64)))
    assert len(a.sessions) == 50

    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "1000000")
    rl = RateLimiter(max_clients=20)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: [rl.check(f"10.0.{i}.{k}") for k in range(200)], range(32)))
    assert len(rl.hits) == 20


def test_idle_sessions_expire(monkeypatch):
    import app.agent as agent_mod

    clock = [1000.0]
    monkeypatch.setattr(agent_mod.time, "monotonic", lambda: clock[0])
    a = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center", Embedder()), Store(), LLMClient(LLMConfig("offline")))
    a.handle("old", "Status of NB-10421? I'm nobody@example.com")
    clock[0] += agent_mod.SESSION_TTL_S + 1
    a.handle("new", "hi")
    assert "old" not in a.sessions
    assert a.handle("old", "Where is my order?").action == "clarify"  # starts fresh, no remembered order number


@pytest.mark.parametrize("body", [
    {"session_id": "", "message": "hi"},
    {"session_id": "x" * 129, "message": "hi"},
    {"session_id": "bad id with spaces", "message": "hi"},
    {"session_id": "ok", "message": "   "},
    {"session_id": "ok", "message": "hi", "email": "not-an-email"},
])
def test_chat_rejects_bad_input(body):
    assert client.post("/chat", json=body).status_code == 422


def test_signed_in_email_is_used_for_order_lookup():
    r = chat("signed-in", "Where is NB-10425?", email=" omar@example.com ")
    assert r["action"] == "lookup_order" and r["order"]["order_id"] == "NB-10425"


def test_staff_can_filter_and_close_tickets():
    r = chat("t-close", "I want to talk to a real person")
    tid = r["ticket_id"]
    assert any(t["id"] == tid for t in client.get("/tickets?status=open", headers=ADMIN).json())
    closed = client.post(f"/tickets/{tid}/close", headers=ADMIN)
    assert closed.status_code == 200 and closed.json()["status"] == "closed"
    assert all(t["id"] != tid for t in client.get("/tickets?status=open", headers=ADMIN).json())
    assert any(t["id"] == tid for t in client.get("/tickets?status=closed", headers=ADMIN).json())
    assert len(client.get("/tickets?limit=1", headers=ADMIN).json()) == 1
    assert client.post("/tickets/999999/close", headers=ADMIN).status_code == 404
    assert client.get("/tickets?status=pending", headers=ADMIN).status_code == 422
    assert client.post(f"/tickets/{tid}/close").status_code == 401


def test_one_conversation_keeps_one_ticket_until_staff_close_it():
    first = chat("t-dup", "I want a human")
    again = chat("t-dup", "Hello?? This is ridiculous, I need a real person")
    assert again["handoff"] and again["ticket_id"] == first["ticket_id"] and "already" in again["answer"]
    t = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == first["ticket_id"])
    assert "ridiculous" in t["transcript"]
    assert sum(t["session_id"] == "t-dup" for t in client.get("/tickets", headers=ADMIN).json()) == 1

    client.post(f"/tickets/{first['ticket_id']}/close", headers=ADMIN)
    later = chat("t-dup", "Can I talk to someone again?")
    assert later["ticket_id"] != first["ticket_id"]


def test_chat_is_rate_limited_per_client(monkeypatch):
    from app.main import RateLimiter, limiter
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "3")
    limiter.hits.clear()
    codes = [client.post("/chat", json={"session_id": f"rl{i}", "message": "Do you ship to Canada?"}).status_code
             for i in range(4)]
    assert codes == [200, 200, 200, 429]  # a new session id per message does not get around it
    r = client.post("/chat", json={"session_id": "rl9", "message": "hi"})
    assert int(r.headers["Retry-After"]) >= 1
    limiter.hits.clear()

    rl = RateLimiter(max_clients=2)
    for t in (0, 1, 2):
        rl.check("a", now=t)
    with pytest.raises(HTTPException) as exc_info:
        rl.check("a", now=30)
    assert exc_info.value.status_code == 429
    rl.check("a", now=61)  # the window slides
    rl.check("b", now=61)
    rl.check("c", now=61)
    assert list(rl.hits) == ["b", "c"]  # memory stays bounded


def test_order_number_format_is_configurable():
    import pytest

    from app.agent import compile_order_re

    nb = compile_order_re(r"NB-\d{5}", "NB-10421")
    assert nb.search("Where is nb-10421?").group(0) == "nb-10421"
    assert not nb.search("NB-104211") and not nb.search("XNB-10421")
    shop = compile_order_re(r"#?\d{4,6}", "#1001")
    assert shop.search("order #1001 please").group(0) == "#1001"
    assert shop.search("it's 1002").group(0) == "1002"
    with pytest.raises(ValueError, match="does not match"):
        compile_order_re(r"NB-\d{5}", "#1001")
    with pytest.raises(ValueError, match="not a valid regular expression"):
        compile_order_re(r"NB-(\d{5}", "NB-10421")


def test_reindex_keeps_the_old_index_when_the_folder_is_gone(monkeypatch, tmp_path):
    from app.main import kb
    monkeypatch.setattr(kb, "folder", tmp_path / "moved")
    r = client.post("/reindex", headers=ADMIN)
    assert r.status_code == 503 and "not found" in r.json()["detail"]
    assert client.get("/health").json()["sections_indexed"] == 18


def test_cors_is_off_by_default_and_allows_only_listed_origins(monkeypatch):
    import importlib

    import app.main as main_mod
    pre = {"Origin": "https://shop.example.com", "Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "content-type"}
    assert "access-control-allow-origin" not in client.options("/chat", headers=pre).headers

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://shop.example.com/, https://www.shop.example.com")
    try:
        cors_client = TestClient(importlib.reload(main_mod).app)
        ok = cors_client.options("/chat", headers=pre)
        assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "https://shop.example.com"
        bad = cors_client.options("/chat", headers={**pre, "Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in bad.headers
    finally:
        monkeypatch.delenv("ALLOWED_ORIGINS")
        importlib.reload(main_mod)


@pytest.mark.parametrize("name, raw, cast, low, high, message", [
    ("RATE_LIMIT_PER_MIN", "abc", int, 0, None, "RATE_LIMIT_PER_MIN must be a whole number, got 'abc'"),
    ("MAX_SESSIONS", "0", int, 1, None, "MAX_SESSIONS must be at least 1, got '0'"),
    ("MIN_SIMILARITY", "1.5", float, 0, 1, "MIN_SIMILARITY must be between 0 and 1, got '1.5'"),
])
def test_bad_numeric_settings_name_the_variable(monkeypatch, name, raw, cast, low, high, message):
    from app.agent import env_number

    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=re.escape(message)):
        env_number(name, 1, cast, low, high)


def test_numeric_settings_fall_back_to_defaults(monkeypatch):
    from app.agent import env_number

    monkeypatch.setenv("SESSION_TTL_S", " ")
    assert env_number("SESSION_TTL_S", 86400, float) == 86400.0
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "0")
    assert env_number("RATE_LIMIT_PER_MIN", 30, low=0) == 0


def test_orders_can_be_reloaded_and_a_bad_export_keeps_the_old_ones(monkeypatch, tmp_path):
    import app.main as main_mod

    original = main_mod.ORDERS
    new = tmp_path / "orders.csv"
    new.write_text("order_id,email,status\nNB-99999,new@example.com,shipped\n", encoding="utf-8")
    monkeypatch.setattr(main_mod, "ORDERS", new)
    assert client.post("/orders/reload").status_code in (401, 503)
    try:
        assert client.post("/orders/reload", headers=ADMIN).json() == {"orders_loaded": 1}
        assert main_mod.store.lookup_order("NB-99999", "new@example.com") is not None

        new.write_text("order_id,email,status\n,new@example.com,shipped\n", encoding="utf-8")
        r = client.post("/orders/reload", headers=ADMIN)
        assert r.status_code == 503 and "current orders kept" in r.json()["detail"]
        assert main_mod.store.lookup_order("NB-99999", "new@example.com") is not None
    finally:
        main_mod.store.load_orders(original)


@pytest.mark.parametrize("message", ["hi", "Hello!", "good morning", "thanks!", "Thank you so much.", "ok bye"])
def test_greetings_and_thanks_get_a_reply_without_a_ticket(message):
    r = client.post("/chat", json={"session_id": "smalltalk-1", "message": message}).json()
    assert r["action"] == "clarify" and r["ticket_id"] is None and not r["handoff"]


def test_a_greeting_with_a_question_is_still_answered():
    r = client.post("/chat", json={"session_id": "smalltalk-2", "message": "Hello, do you ship to Canada?"}).json()
    assert r["action"] == "answer" and "Canada" in r["answer"]


@pytest.mark.parametrize("second", ["maria@example.com.", "It's maria@example.com.", "maria@example.com!"])
def test_an_email_at_the_end_of_a_sentence_still_finds_the_order(second):
    sid = f"dot-{len(second)}-{second[-1] == '!'}"
    client.post("/chat", json={"session_id": sid, "message": "Where is my order NB-10421?"})
    r = client.post("/chat", json={"session_id": sid, "message": second}).json()
    assert r["action"] == "lookup_order" and r["order"] and r["order"]["status"] == "shipped"


def test_handoff_without_an_email_asks_where_to_reply_and_saves_it():
    first = client.post("/chat", json={"session_id": "noemail-1", "message": "I want to talk to a human"}).json()
    assert first["handoff"] and "what email address should they reply to?" in first["answer"]
    second = client.post("/chat", json={"session_id": "noemail-1", "message": "It's jo@example.com."}).json()
    assert second["ticket_id"] == first["ticket_id"] and "jo@example.com" in second["answer"]
    ticket = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == first["ticket_id"])
    assert ticket["email"] == "jo@example.com"


def test_an_email_sent_after_staff_closed_the_ticket_is_not_added_to_it():
    first = client.post("/chat", json={"session_id": "noemail-2", "message": "I want to talk to a human"}).json()
    assert client.post(f"/tickets/{first['ticket_id']}/close", headers=ADMIN).status_code == 200
    second = client.post("/chat", json={"session_id": "noemail-2", "message": "It's jo@example.com."}).json()
    assert second["ticket_id"] != first["ticket_id"] and "jo@example.com" in second["answer"]
    new = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == second["ticket_id"])
    assert new["status"] == "open" and new["email"] == "jo@example.com"
    closed = next(t for t in client.get("/tickets", headers=ADMIN).json() if t["id"] == first["ticket_id"])
    assert closed["status"] == "closed" and closed["email"] == ""

def test_handoff_with_a_known_email_does_not_ask_for_one():
    r = client.post("/chat", json={"session_id": "withemail-1", "message": "I want to talk to a human",
                                   "email": "maria@example.com"}).json()
    assert r["handoff"] and "reply by email" in r["answer"] and "?" not in r["answer"]


class AnswerLLM(LLMClient):
    """Routes by rules (the router call fails) and gives a fixed answer text."""

    def __init__(self, text):
        self.config = LLMConfig(provider="fake", model="fake")
        self.text = text

    def complete(self, system, user, max_tokens=1024):
        if system.startswith("You route"):
            raise LLMError("router off for this test")
        return self.text


@pytest.mark.parametrize("text", ["NO_ANSWER", "NO_ANSWER.", " `NO_ANSWER` "])
def test_model_finding_no_answer_hands_off_instead_of_quoting_the_section(text):
    agent = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center"),
                         Store(":memory:", ROOT / "sample_data" / "orders.csv"), AnswerLLM(text))
    r = agent.handle("s", "How long is the return window?", email="ann@example.com")
    assert r.action == "handoff" and r.ticket_id and "don't have a reliable answer" in r.answer


def test_an_empty_model_answer_falls_back_to_the_help_center_text():
    agent = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center"),
                         Store(":memory:", ROOT / "sample_data" / "orders.csv"), AnswerLLM("  "))
    r = agent.handle("s", "How long is the return window?")
    assert r.action == "answer" and "30 days" in r.answer


def test_articles_saved_with_a_bom_crlf_or_windows_1252_are_read(tmp_path):
    (tmp_path / "returns.md").write_bytes("\ufeff# Returns\r\n\r\n## Return window\r\nYou have 30 days.\r\n".encode("utf-8"))
    (tmp_path / "cafe.md").write_bytes("# Caf\xe9 hours\n\n## Opening\nWe open at 8 \x96 every day.\n".encode("latin-1"))
    kb = KnowledgeBase(tmp_path, Embedder())
    labels = {c.id: c.label for c in kb.chunks}
    assert labels == {"cafe#opening": "Café hours > Opening", "returns#return-window": "Returns > Return window"}
    assert "\u2013" in next(c.text for c in kb.chunks if c.id == "cafe#opening")


def test_too_few_embeddings_fall_back_to_keyword_search(capsys):
    class ShortEmbedder(FakeEmbedder):  # an endpoint that silently drops part of a large batch
        def embed(self, texts):
            return super().embed(texts)[: max(1, len(texts) - 3)]

    kb = KnowledgeBase(ROOT / "sample_data" / "help_center", ShortEmbedder())
    assert kb._vectors == [] and "got 15 embeddings for 18 sections" in capsys.readouterr().out
    assert kb.search("How long is the return window?")[0].chunk.id.startswith("returns#")


@pytest.mark.parametrize("stored, typed", [("#1001", "1001"), ("1001", "#1001"), ("#1001", "#1001"), ("NB-10421", "nb-10421")])
def test_order_numbers_match_with_or_without_a_hash(tmp_path, stored, typed):
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text(f"order_id,email,status\n{stored},ann@example.com,processing\n")
    store = Store(":memory:", csv_path)
    assert store.lookup_order(typed, "ann@example.com")["order_id"] == stored
    assert store.lookup_order(typed, "someone@else.example") is None


def test_mentioning_an_agent_or_someone_is_not_a_handoff_request():
    from app.agent import HUMAN_RE

    for text in ("my travel agent booked it", "someone took my parcel from the porch"):
        assert not HUMAN_RE.search(text)
    for text in ("I want a human", "can someone help me", "I need a support agent", "talk to someone"):
        assert HUMAN_RE.search(text)


def test_order_reply_leaves_out_blank_shipping_fields(tmp_path):
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text(
        "order_id,email,status,items,total_usd,ordered_on,shipped_on,carrier,tracking,eta\n"
        "NB-20001,a@example.com,Shipped,Mug,9,2026-12-01,2026-12-02,,,\n"
        "NB-20002,a@example.com,delivered,Mug,9,2026-12-01,,,,\n",
        encoding="utf-8",
    )
    agent = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center"),
                         Store(":memory:", csv_path), LLMClient(LLMConfig("offline")))
    shipped = agent.handle("s1", "Where is my order NB-20001?", "a@example.com").answer
    assert shipped == ("Order NB-20001 shipped on 2026-12-02. "
                       "The tracking number isn't in our system yet.")
    delivered = agent.handle("s2", "Where is my order NB-20002?", "a@example.com").answer
    assert delivered == "Order NB-20002 was delivered."


def test_message_with_no_words_gets_a_question_not_a_ticket():
    store = Store(":memory:", ROOT / "sample_data" / "orders.csv")
    agent = SupportAgent(KnowledgeBase(ROOT / "sample_data" / "help_center"), store, LLMClient(LLMConfig("offline")))
    for i, text in enumerate(["???", "🙂", "..."]):
        r = agent.handle(f"s{i}", text)
        assert r.action == "clarify" and r.ticket_id is None, text
    assert store.tickets() == []


def test_order_number_typed_with_a_space_or_a_phone_dash_is_found():
    from app.agent import find_order_id

    for text in ("NB 10421", "nb–10421", "my order is NB — 10421 thanks"):
        assert find_order_id(text) == "NB-10421", text
    assert find_order_id("I bought 2 bags") is None
