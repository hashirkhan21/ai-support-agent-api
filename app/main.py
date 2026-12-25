"""FastAPI service. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .agent import EMAIL_RE, SupportAgent, env_number, reply_to_dict
from .kb import KnowledgeBase
from .llm import LLMClient
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DOCS = Path(os.getenv("HELP_CENTER_DIR", ROOT / "sample_data" / "help_center"))
ORDERS = Path(os.getenv("ORDERS_CSV", ROOT / "sample_data" / "orders.csv"))

app = FastAPI(title="Support Agent API", version="0.1.0",
              description="AI support assistant: help-center answers with citations, order lookup, human handoff.")
# Browsers only let a website's chat widget call this API if its origin is listed, e.g.
# ALLOWED_ORIGINS=https://shop.example.com,https://www.shop.example.com. Unset: no cross-origin access.
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if ALLOWED_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["POST", "GET"],
                       allow_headers=["content-type"])
kb = KnowledgeBase(DOCS)
store = Store(os.getenv("DB_PATH", ":memory:"), ORDERS)
agent = SupportAgent(kb, store, LLMClient())


class ChatIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:@-]+$", examples=["web-123"])
    message: str = Field(..., min_length=1, max_length=2000, examples=["Do you ship to Canada?"])
    email: str = Field("", max_length=254, description="optional, if the customer is signed in")

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message is empty")
        return v

    @field_validator("email")
    @classmethod
    def email_or_empty(cls, v: str) -> str:
        v = v.strip()
        if v and not EMAIL_RE.fullmatch(v):
            raise ValueError("email does not look like an email address")
        return v


def require_admin(authorization: str = Header("", description="Bearer <ADMIN_TOKEN>")) -> None:
    """Guard staff-only endpoints. Tickets hold customer emails and full transcripts.

    With ADMIN_TOKEN unset the endpoints are switched off rather than left open.
    """
    token = os.getenv("ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(503, "staff endpoints are disabled: set ADMIN_TOKEN to enable them")
    scheme, _, given = authorization.partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(given.strip(), token):
        raise HTTPException(401, "missing or wrong admin token", headers={"WWW-Authenticate": "Bearer"})


class RateLimiter:
    """Sliding one-minute window of /chat requests per client address, kept in memory.

    Each message can cost a model call, so one client hammering the endpoint is capped.
    RATE_LIMIT_PER_MIN=0 turns it off. Behind a reverse proxy, set FORWARDED_ALLOW_IPS to the proxy's IP
    so uvicorn uses the visitor's address from X-Forwarded-For rather than the proxy's (see the README).
    """

    def __init__(self, max_clients: int = 10000):
        self.hits: OrderedDict[str, deque] = OrderedDict()
        self.max_clients = max_clients
        self.lock = threading.Lock()

    def check(self, client: str, now: float | None = None) -> None:
        limit = env_number("RATE_LIMIT_PER_MIN", 30, low=0)
        if limit <= 0:
            return
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.hits.pop(client, None) or deque()
            while q and now - q[0] >= 60:
                q.popleft()
            self.hits[client] = q
            while len(self.hits) > self.max_clients:
                self.hits.popitem(last=False)
            if len(q) >= limit:
                retry = max(1, int(60 - (now - q[0])) + 1)
                raise HTTPException(429, "too many messages, please wait a moment", headers={"Retry-After": str(retry)})
            q.append(now)


limiter = RateLimiter()
env_number("RATE_LIMIT_PER_MIN", 30, low=0)  # a bad value stops startup instead of failing every /chat


@app.get("/health")
def health():
    return {"ok": True, "sections_indexed": len(kb.chunks), "llm": agent.llm.config.provider}


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    limiter.check(request.client.host if request.client else "unknown")
    return reply_to_dict(agent.handle(body.session_id, body.message, body.email))


@app.post("/reindex", dependencies=[Depends(require_admin)])
def reindex():
    try:
        return {"sections_indexed": kb.reload()}
    except FileNotFoundError as exc:  # the current index stays in use
        raise HTTPException(503, str(exc)) from exc


@app.post("/orders/reload", dependencies=[Depends(require_admin)])
def reload_orders():
    """Re-read ORDERS_CSV after a new export, without a restart. A bad file keeps the current orders."""
    try:
        return {"orders_loaded": store.load_orders(ORDERS)}
    except FileNotFoundError as exc:
        raise HTTPException(503, f"order export not found: {ORDERS}") from exc
    except ValueError as exc:
        raise HTTPException(503, f"order export not loaded, current orders kept: {exc}") from exc


@app.get("/tickets", dependencies=[Depends(require_admin)])
def tickets(status: Literal["open", "closed"] | None = None, limit: int = Query(100, ge=1, le=1000)):
    return store.tickets(status, limit)


@app.post("/tickets/{ticket_id}/close", dependencies=[Depends(require_admin)])
def close_ticket(ticket_id: int):
    ticket = store.close_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(404, "no such ticket")
    return ticket
