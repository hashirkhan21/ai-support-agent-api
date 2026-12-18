# Support Agent API: AI customer support with citations, order lookup and human handoff

[![tests](https://github.com/hashirkhan21/ai-support-agent-api/actions/workflows/tests.yml/badge.svg)](https://github.com/hashirkhan21/ai-support-agent-api/actions/workflows/tests.yml)

A FastAPI service that a website chat widget, WhatsApp bot or helpdesk can call. It answers customers from
the company's help center with citations, checks order status from the order database (only after the
customer's email matches the order), and hands the conversation to a human with a ticket and full transcript
when it is asked to, the customer is upset, or the help center does not have the answer. It does not guess.

The sample data is a fictional coffee shop, "Northbean Coffee": 6 help-center articles (18 sections) and 5 orders.

## What a client gets

- **Answers grounded in their own help center**, each with a citation back to the article and section.
- **Order status without a human**: the agent asks for the order number and email, verifies they match,
  and replies with carrier, tracking number and delivery date. A wrong email reveals nothing, and after 3
  failed matches in one conversation it hands off to a person instead of letting anyone keep guessing.
- **Safe handoff**: a ticket with the whole conversation, so the customer never repeats themselves.
- **No confident wrong answers**: when retrieval confidence is low, or the model reads the matched sections
  and says they don't answer the question, the agent escalates instead.
- **No tickets for small talk**: a message that is only "hi", "thanks" or "bye" gets a short reply, not a handoff.
- **Cost guard**: `/chat` is limited to 30 messages a minute per client address (`RATE_LIMIT_PER_MIN`),
  answered with `429` and `Retry-After`, so one client cannot run up the model bill.
  Behind a reverse proxy or load balancer every request arrives from the proxy's address, so all visitors
  would share one limit: set `FORWARDED_ALLOW_IPS` to the proxy's IP (for example
  `docker run -e FORWARDED_ALLOW_IPS=10.0.0.2 ...`) and uvicorn takes the visitor's address from
  `X-Forwarded-For` instead. Only list the proxy itself, or anyone could pick their own address.
- **Embeddable**: set `ALLOWED_ORIGINS` to the shop's website origins and a browser chat widget there can
  call `/chat` directly; with it unset, browsers on other sites cannot.
- **Provider-agnostic**: Anthropic, any OpenAI-compatible API (OpenAI, Groq, Ollama, vLLM), or fully offline.
- **Measurable**: an evaluation script scores routing and retrieval on a labelled question set, so changes
  to prompts, thresholds or retrieval can be compared with numbers.

## Architecture

```mermaid
flowchart LR
    U[Chat widget / WhatsApp / helpdesk] -->|POST /chat| API[FastAPI]
    API --> R{Router<br/>LLM or rules}
    R -->|question| KB[Help-center search<br/>BM25 + optional embeddings]
    KB --> C{Confident?}
    C -->|yes| A[Answer with citations]
    C -->|no| H
    R -->|order| O[Order lookup tool<br/>order no. + email check]
    R -->|missing detail| Q[Ask for order no. / email]
    R -->|human / upset| H[Ticket + transcript]
    O --> DB[(SQLite orders)]
    H --> T[(Tickets)]
```

| File | Role |
| --- | --- |
| `app/main.py` | API: `POST /chat`, `GET /health`, and staff-only `POST /reindex`, `POST /orders/reload`, `GET /tickets`, `POST /tickets/{id}/close` (admin token) |
| `app/agent.py` | Routing, conversation memory per session, the four actions |
| `app/kb.py` | Chunks markdown by `##` section (intro text becomes an Overview section); BM25 search, fused with embeddings (reciprocal rank fusion) when configured |
| `app/store.py` | SQLite orders and tickets |
| `app/llm.py` | One client for Anthropic, OpenAI-compatible APIs, or offline |
| `scripts/evaluate.py` | Routing accuracy and retrieval hit@1 / hit@3 on `sample_data/eval.jsonl` |

## Run it

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload            # open http://localhost:8000/docs
pytest -q
python scripts/evaluate.py
```

or with Docker:

```bash
docker build -t support-agent . && docker run -p 8000:8000 support-agent
```

It runs with no API key: routing uses rules and answers quote the best help-center sentences. To use a model
and dense retrieval:

```bash
export LLM_PROVIDER=anthropic           # or openai (also Groq, Together, Ollama, vLLM via LLM_BASE_URL)
export LLM_MODEL=<a model your provider offers>
export LLM_API_KEY=...
export EMBEDDINGS_MODEL=<an embeddings model>   # optional, any OpenAI-compatible /embeddings endpoint
```

Staff endpoints are off until you set a token. Tickets hold customer emails and transcripts, so
the staff endpoints need `Authorization: Bearer <ADMIN_TOKEN>`:

```bash
export ADMIN_TOKEN=$(openssl rand -hex 24)
curl -s "localhost:8000/tickets?status=open&limit=50" -H "Authorization: Bearer $ADMIN_TOKEN"
curl -s -X POST localhost:8000/tickets/1/close -H "Authorization: Bearer $ADMIN_TOKEN"
curl -s -X POST localhost:8000/orders/reload -H "Authorization: Bearer $ADMIN_TOKEN"   # after a new ORDERS_CSV export
```

Point `HELP_CENTER_DIR` at a folder of markdown articles and `ORDERS_CSV` at an order export to use a real
store's data (columns are matched by name; `order_id`, `email` and `status` are required; the export is read as the full order list on each start, so orders removed from it can no longer be looked up, while tickets in `DB_PATH` are kept); set `ORDER_ID_PATTERN` and `ORDER_ID_EXAMPLE` to the store's order-number format (for example `#?\d{4,6}` and `#1001`);
replace `Store.lookup_order` with a Shopify or database call for live orders.

## Sample conversation

```bash
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id":"demo","message":"Can I return opened coffee?"}'
```

```json
{
  "answer": "Unopened coffee and equipment can be returned within 30 days of delivery. Opened coffee cannot be returned unless it arrived damaged or was the wrong item. [1]",
  "action": "answer",
  "confidence": 1.0,
  "citations": [{"n": 1, "id": "returns#return-window", "label": "Returns and refunds > Return window"}],
  "handoff": false, "ticket_id": null, "order": null
}
```

A multi-turn order check (from `tests/test_api.py`):

```
customer: Where is my order?
agent:    Happy to check that. What's your order number? It looks like NB-10421.
customer: It's NB-10425
agent:    Thanks. To protect your details, what email address was order NB-10425 placed with?
customer: omar@example.com
agent:    Order NB-10425 shipped on 2026-12-08 with FedEx (tracking 771234567890) and is due by 2026-12-12.
```

A question the help center does not cover:

```
customer: Do you sell gift cards?
agent:    I don't have a reliable answer to that in our help center, so I've asked the team to reply
          (ticket #1). They'll email you within one business day.
```

## Evaluation

`python scripts/evaluate.py` on the 24 labelled questions in `sample_data/eval.jsonl`, offline backend
(keyword retrieval only, no model):

```
backend: offline
routing accuracy: 21/24 = 88%
retrieval hit@1:  11/17 = 65%
retrieval hit@3:  13/17 = 76%
```

The misses are mostly vocabulary gaps ("UK" vs "United Kingdom", "ratio" vs "15 grams ... 250 ml"), which
is what the optional embeddings retrieval is for. These numbers are for the offline baseline on a small
hand-written set; run the same script with `EMBEDDINGS_MODEL` and an LLM configured to measure the
upgrade on a client's own questions.

## Tests

GitHub Actions runs the suite on Python 3.11 and 3.13 for every push and pull request (no API keys needed).

`pytest -q` covers citations, the multi-turn order flow, that order details never leak with a wrong
email, ticket creation with transcript, refusing to guess on unknown questions, embeddings fusion (with a fake
embedder) and falling back to rules when the LLM provider is down. It also checks the admin token on staff
endpoints, input validation, session limits, one ticket per conversation, closing tickets, the rate limit,
CORS, order-export import, help-center chunking, and the store under concurrent requests. The Docker image is
built and smoke-tested in CI. The LLM and embeddings providers are only exercised through fakes here.

`tests/test_llm_client.py` fakes the HTTP layer to check the LLM client's retry rules: rate limits,
5xx errors and timeouts are retried, a bad key fails at once.
