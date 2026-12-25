"""The support agent: decide what to do with each message, then do it.

Actions
- answer:       answer from the help center, with citations
- lookup_order: check an order's status (needs order number + matching email)
- handoff:      open a ticket for a human (asked for a person, upset, or the help center has no answer)
- clarify:      ask for a missing detail (order number or email)
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .kb import KnowledgeBase
from .llm import LLMClient, LLMError
from .store import Store

# Order numbers in the store's own format; the sample shop uses NB-12345. A Shopify store might use
# ORDER_ID_PATTERN='#?\d{4,6}' with ORDER_ID_EXAMPLE='#1001'.
ORDER_ID_PATTERN = os.getenv("ORDER_ID_PATTERN", r"NB-\d{5}")
ORDER_ID_EXAMPLE = os.getenv("ORDER_ID_EXAMPLE", "NB-10421")


def compile_order_re(pattern: str, example: str) -> re.Pattern:
    try:
        rx = re.compile(rf"(?<![\w-])(?:{pattern})(?![\w-])", re.I)
    except re.error as exc:
        raise ValueError(f"ORDER_ID_PATTERN is not a valid regular expression: {exc}") from exc
    if not rx.fullmatch(example):
        raise ValueError(f"ORDER_ID_EXAMPLE {example!r} does not match ORDER_ID_PATTERN {pattern!r}")
    return rx


ORDER_RE = compile_order_re(ORDER_ID_PATTERN, ORDER_ID_EXAMPLE)


def find_order_id(message: str) -> str | None:
    """The order number in a message, upper-cased. Also finds it when a phone turned the hyphen
    into a dash ("NB–10421") or the customer typed a space ("NB 10421")."""
    for text in (message, re.sub(r"(?<=[A-Za-z])(?:\s*[–—]\s*|\s+)(?=\d)", "-", message)):
        if m := ORDER_RE.search(text):
            return m.group(0).upper()
    return None
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")  # no trailing dot: "my email is jo@x.com."
# Asking for a person. Bare "agent" or "someone" is not enough: "my travel agent booked it"
# and "someone took my parcel" are not requests for a human.
HUMAN_RE = re.compile(
    r"\b(human|real person|representative|live (?:agent|person|chat)|(?:an?|support|customer service|real) agent"
    r"|(?:speak|talk|chat) (?:to|with)|(?:can|could|need|want) someone|call me)\b",
    re.I,
)
UPSET_RE = re.compile(r"\b(ridiculous|terrible|furious|unacceptable|scam|worst|angry|lawyer|chargeback)\b", re.I)
# A whole message that is only a greeting, thanks or goodbye: answered politely, without a ticket.
GREETING_RE = re.compile(r"(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening))(?: there)?", re.I)
THANKS_RE = re.compile(r"(?:ok(?:ay)?[ ,]*)?(?:thanks?(?: you)?(?: (?:so|very) much)?|thx|ty|cheers|great|perfect|"
                       r"bye|goodbye|that'?s all|ok(?:ay)?)(?:[ ,]*(?:bye|thanks?(?: you)?))?", re.I)
ORDER_INTENT_RE = re.compile(r"\b(my order|where is|where's|track|tracking|status of|hasn't arrived|has not arrived|not arrived)\b", re.I)

def env_number(name: str, default: float, cast=int, low: float = 1, high: float | None = None):
    """Read a numeric setting, naming the variable if it is not a number or is out of range."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return cast(default)
    try:
        value = cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a{'' if cast is float else ' whole'} number, got {raw!r}") from None
    if value < low or (high is not None and value > high):
        bounds = f"between {low} and {high}" if high is not None else f"at least {low}"
        raise ValueError(f"{name} must be {bounds}, got {raw!r}")
    return value


MAX_FAILED_LOOKUPS = env_number("MAX_FAILED_LOOKUPS", 3)  # then hand off instead of letting someone guess emails
MAX_SESSIONS = env_number("MAX_SESSIONS", 10000)          # oldest idle conversations are dropped past this
SESSION_TTL_S = env_number("SESSION_TTL_S", 24 * 3600, float)  # and any conversation idle this long
MAX_HISTORY = 40                                              # turns kept per conversation
MIN_COVERAGE = 0.5     # share of question keywords that must appear in the best section
MIN_SCORE = 2.0        # BM25 score floor for the best section
MIN_SIMILARITY = env_number("MIN_SIMILARITY", 0.5, float, 0, 1)  # used instead when embeddings are enabled

ROUTER_PROMPT = """You route messages for a coffee shop's support assistant. Return ONLY JSON:
{"action": "answer" | "lookup_order" | "handoff" | "clarify",
 "order_id": "the order number (like ORDER_EXAMPLE) or empty", "email": "email or empty",
 "reason": "short reason"}
- lookup_order: they ask about a specific order's status/tracking/delivery.
- handoff: they ask for a human, are clearly upset, or want something only staff can do (refund approval, account deletion).
- clarify: they ask about an order but did not give an order number or email (check the conversation).
- answer: any question the help center could answer.""".replace("ORDER_EXAMPLE", ORDER_ID_EXAMPLE)

ANSWER_PROMPT = """You are a friendly support assistant for Northbean Coffee (a fictional shop).
Answer the customer using ONLY the help-center sections provided. Keep it under 80 words.
Cite sections like [1] or [2]. If the sections do not contain the answer, reply exactly: NO_ANSWER"""


@dataclass
class Citation:
    n: int
    id: str
    label: str


@dataclass
class Reply:
    answer: str
    action: str
    confidence: float = 0.0
    citations: list[Citation] = field(default_factory=list)
    handoff: bool = False
    ticket_id: int | None = None
    order: dict | None = None


@dataclass
class Session:
    history: list[tuple[str, str]] = field(default_factory=list)
    order_id: str = ""
    email: str = ""
    failed_lookups: int = 0
    ticket_id: int | None = None  # open handoff ticket for this conversation, if any
    needs_reply_email: bool = False  # the ticket has no email to reply to, and we asked for one
    last_seen: float = field(default_factory=time.monotonic)

    def transcript(self) -> str:
        return "\n".join(f"{who}: {text}" for who, text in self.history[-12:])


class SupportAgent:
    def __init__(self, kb: KnowledgeBase, store: Store, llm: LLMClient):
        self.kb, self.store, self.llm = kb, store, llm
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self._sessions_lock = threading.Lock()  # requests arrive on several threads at once

    def _session(self, session_id: str) -> Session:
        """Get or start a conversation, keeping memory bounded: idle and oldest sessions are dropped."""
        with self._sessions_lock:
            now = time.monotonic()
            s = self.sessions.pop(session_id, None)
            if s is None or now - s.last_seen > SESSION_TTL_S:
                s = Session()
            s.last_seen = now
            self.sessions[session_id] = s  # most recent at the end
            while self.sessions:
                oldest_id, oldest = next(iter(self.sessions.items()))
                if len(self.sessions) > MAX_SESSIONS or now - oldest.last_seen > SESSION_TTL_S:
                    del self.sessions[oldest_id]
                else:
                    break
            return s

    # ------------------------------------------------------------ public
    def handle(self, session_id: str, message: str, email: str = "") -> Reply:
        s = self._session(session_id)
        s.history.append(("customer", message))
        if found := find_order_id(message):
            s.order_id = found
        if m := EMAIL_RE.search(message):
            s.email = m.group(0).lower()
        if email:
            s.email = email.lower()

        if s.needs_reply_email and s.email and s.ticket_id and len(message.split()) <= 8:
            # the reply to "What email address should they reply to?"
            s.needs_reply_email = False
            if self.store.update_open_ticket(s.ticket_id, s.transcript() + f"\nassistant: (email added: {s.email})",
                                             s.email, s.order_id):
                reply = Reply(f"Thanks, the team will reply to {s.email} (ticket #{s.ticket_id}).", "handoff",
                              handoff=True, ticket_id=s.ticket_id)
                s.history.append(("assistant", reply.answer))
                return reply
            # staff closed it in the meantime: a new ticket, so the email still reaches someone
            s.ticket_id = None
            reply = self._handoff(session_id, s, message, "reply email sent after the earlier ticket was closed")
            reply.answer = (f"Thanks. Your earlier ticket was already closed, so I've opened a new one "
                            f"(ticket #{reply.ticket_id}) and the team will reply to {s.email}.")
            s.history.append(("assistant", reply.answer))
            return reply
        bare = re.sub(r"[\s!.,?:)(-]+$", "", message.strip())
        if not re.search(r"\w", message):
            # "???" or a lone emoji: ask what they need instead of opening a ticket nobody can act on
            reply = Reply("Could you tell me a little more about what you need? I can answer questions about "
                          f"our products and policies, or check an order (like {ORDER_ID_EXAMPLE}).", "clarify")
            s.history.append(("assistant", reply.answer))
            del s.history[:-MAX_HISTORY]
            return reply
        if GREETING_RE.fullmatch(bare) or THANKS_RE.fullmatch(bare):
            text = ("Hi! How can I help? I can answer questions about our products and policies, or check an "
                    f"order if you send its number (like {ORDER_ID_EXAMPLE}) and your email."
                    if GREETING_RE.fullmatch(bare) else "You're welcome! If anything else comes up, just ask.")
            reply = Reply(text, "clarify")
            s.history.append(("assistant", reply.answer))
            del s.history[:-MAX_HISTORY]
            return reply
        action = self._route(s, message)
        if action == "handoff":
            reply = self._handoff(session_id, s, message, "customer asked for a person or is upset")
        elif action in ("lookup_order", "clarify"):
            reply = self._order(session_id, s, message)
        else:
            reply = self._answer(session_id, s, message)
        s.history.append(("assistant", reply.answer))
        del s.history[:-MAX_HISTORY]
        return reply

    # ------------------------------------------------------------ routing
    def _route(self, s: Session, message: str) -> str:
        if not self.llm.is_offline:
            try:
                data = self.llm.complete_json(ROUTER_PROMPT, s.transcript(), 200)
                if data.get("order_id") and ORDER_RE.fullmatch(str(data["order_id"]).strip()):
                    s.order_id = str(data["order_id"]).upper().strip()
                if data.get("email") and EMAIL_RE.fullmatch(str(data["email"]).strip()):
                    s.email = str(data["email"]).lower().strip()
                if data.get("action") in ("answer", "lookup_order", "handoff", "clarify"):
                    return data["action"]
            except LLMError as exc:
                print(f"router fell back to rules: {exc}")
        if HUMAN_RE.search(message) or UPSET_RE.search(message):
            return "handoff"
        if find_order_id(message) or ORDER_INTENT_RE.search(message):
            return "lookup_order"
        # a short reply with an email ("maria@example.com." or "It's maria@example.com") after we asked
        # for one continues the order lookup
        if s.order_id and EMAIL_RE.search(message) and len(message.split()) <= 6:
            return "lookup_order"
        return "answer"

    # ------------------------------------------------------------ actions
    def _order(self, session_id: str, s: Session, message: str) -> Reply:
        if s.failed_lookups >= MAX_FAILED_LOOKUPS:
            reply = self._handoff(session_id, s, message, f"{s.failed_lookups} order lookups did not match")
            reply.answer = ("I wasn't able to match those order details, so I've asked the team to help "
                            f"(ticket #{reply.ticket_id}). They'll email you within one business day.")
            return reply
        if not s.order_id:
            return Reply(f"Happy to check that. What's your order number? It looks like {ORDER_ID_EXAMPLE}.", "clarify")
        if not s.email:
            return Reply(f"Thanks. To protect your details, what email address was order {s.order_id} placed with?", "clarify")
        order = self.store.lookup_order(s.order_id, s.email)
        if not order:
            s.failed_lookups += 1
            return Reply(
                f"I couldn't find order {s.order_id} for {s.email}. Could you double-check the order number and email?",
                "lookup_order",
            )
        s.failed_lookups = 0
        st = order["status"].strip().lower()
        if st == "shipped":
            text = f"Order {order['order_id']} {_shipped(order)}"
            text += f" and is due by {order['eta']}." if order["eta"] else "."
            if not order["tracking"]:
                text += " The tracking number isn't in our system yet."
        elif st == "delivered":
            text = f"Order {order['order_id']} was delivered"
            text += f" ({_shipped(order, tracking=False)})." if order["shipped_on"] or order["carrier"] else "."
        elif st == "processing":
            text = (f"Order {order['order_id']} was placed on {order['ordered_on']} and is being packed. "
                    "You'll get a tracking link by email when it ships.")
        else:
            text = f"Order {order['order_id']} is {st}. If that's unexpected, I can connect you with the team."
        safe = {k: order[k] for k in ("order_id", "status", "items", "ordered_on", "shipped_on", "carrier", "tracking", "eta")}
        return Reply(text, "lookup_order", confidence=1.0, order=safe)

    def _handoff(self, session_id: str, s: Session, message: str, why: str) -> Reply:
        if s.ticket_id and self.store.update_open_ticket(s.ticket_id, s.transcript(), s.email, s.order_id):
            # One conversation, one ticket: asking again (or getting more upset) adds to the same ticket.
            return Reply(
                f"Your conversation is already with our support team (ticket #{s.ticket_id}), and I've added "
                f"this message to it. {self._reply_by(s)}",
                "handoff", handoff=True, ticket_id=s.ticket_id,
            )
        tid = self.store.create_ticket(session_id, "handoff", f"{why}: {message[:200]}", s.transcript(), s.email, s.order_id)
        s.ticket_id = tid
        return Reply(
            f"I've passed this to our support team (ticket #{tid}) with our conversation so far, so you won't need "
            f"to repeat yourself. {self._reply_by(s)}",
            "handoff", handoff=True, ticket_id=tid,
        )

    @staticmethod
    def _reply_by(s: Session) -> str:
        """The team replies by email, so without one on file the customer is asked for it."""
        if s.email:
            return "Someone will reply by email within one business day."
        s.needs_reply_email = True
        return "Someone will reply within one business day: what email address should they reply to?"

    def _answer(self, session_id: str, s: Session, message: str) -> Reply:
        hits = self.kb.search(message, k=3)
        top = hits[0] if hits else None
        if top and top.similarity is not None:
            confident = top.similarity >= MIN_SIMILARITY
        else:
            confident = bool(top and top.coverage >= MIN_COVERAGE and top.score >= MIN_SCORE)
        if not confident:
            return self._no_answer(session_id, s, message, top.coverage if top else 0.0)
        cites = [Citation(i + 1, h.chunk.id, h.chunk.label) for i, h in enumerate(hits)]
        if not self.llm.is_offline:
            try:
                ctx = "\n\n".join(f"[{c.n}] {h.chunk.label}\n{h.chunk.text}" for c, h in zip(cites, hits))
                text = self.llm.complete(ANSWER_PROMPT, f"Sections:\n{ctx}\n\nConversation:\n{s.transcript()}", 300).strip()
                if text.strip(" .`'\"").upper() == "NO_ANSWER":
                    # the model read the sections and found no answer: quoting them anyway would mislead
                    return self._no_answer(session_id, s, message, top.coverage)
                if text:
                    used = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
                    return Reply(text, "answer", top.coverage, [c for c in cites if c.n in used] or cites[:1])
                print("answer model returned nothing, using extractive answer")
            except LLMError as exc:
                print(f"answer fell back to extractive: {exc}")
        text = " ".join(self.kb.best_sentences(message, top.chunk)) + " [1]"
        return Reply(text, "answer", top.coverage, cites[:1])

    def _no_answer(self, session_id: str, s: Session, message: str, confidence: float) -> Reply:
        reply = self._handoff(session_id, s, message, "no help-center answer")
        reply.answer = ("I don't have a reliable answer to that in our help center, so I've asked the team "
                        f"to reply (ticket #{reply.ticket_id}). "
                        + ("They'll email you within one business day." if s.email
                           else "What email address should they reply to?"))
        reply.confidence = confidence
        return reply


def _shipped(order: dict, tracking: bool = True) -> str:
    """'shipped on 2026-12-02 with UPS (tracking 1Z...)', leaving out the parts the export left blank."""
    text = "shipped"
    if order["shipped_on"]:
        text += f" on {order['shipped_on']}"
    if order["carrier"]:
        text += f" with {order['carrier']}"
    if tracking and order["tracking"]:
        text += f" (tracking {order['tracking']})"
    return text


def reply_to_dict(r: Reply) -> dict:
    return json.loads(json.dumps(r, default=lambda o: o.__dict__))
