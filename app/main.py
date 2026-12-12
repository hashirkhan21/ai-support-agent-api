"""FastAPI service. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import SupportAgent, reply_to_dict
from .kb import KnowledgeBase
from .llm import LLMClient
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DOCS = Path(os.getenv("HELP_CENTER_DIR", ROOT / "sample_data" / "help_center"))
ORDERS = Path(os.getenv("ORDERS_CSV", ROOT / "sample_data" / "orders.csv"))

app = FastAPI(title="Support Agent API", version="0.1.0",
              description="AI support assistant: help-center answers with citations, order lookup, human handoff.")
kb = KnowledgeBase(DOCS)
store = Store(os.getenv("DB_PATH", ":memory:"), ORDERS)
agent = SupportAgent(kb, store, LLMClient())


class ChatIn(BaseModel):
    session_id: str = Field(..., examples=["web-123"])
    message: str = Field(..., min_length=1, max_length=2000, examples=["Do you ship to Canada?"])
    email: str = Field("", description="optional, if the customer is signed in")


@app.get("/health")
def health():
    return {"ok": True, "sections_indexed": len(kb.chunks), "llm": agent.llm.config.provider}


@app.post("/chat")
def chat(body: ChatIn):
    return reply_to_dict(agent.handle(body.session_id, body.message, body.email))


@app.post("/reindex")
def reindex():
    return {"sections_indexed": kb.reload()}


@app.get("/tickets")
def tickets():
    return store.tickets()
