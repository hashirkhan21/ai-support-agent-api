"""Knowledge base: markdown help-center articles, chunked by section, searched with BM25."""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from .text import BM25, tokens


@dataclass
class Chunk:
    id: str           # e.g. "returns#return-window"
    doc_title: str
    section: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.doc_title} > {self.section}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float   # share of the question's keywords found in this chunk (0-1)
    similarity: float | None = None  # cosine similarity when embeddings are enabled


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def chunk_markdown(doc_id: str, md: str) -> list[Chunk]:
    """Split an article into one chunk per "## " section.

    Text before the first section (or a whole article with no sections) becomes an "Overview" chunk,
    so it is searchable instead of silently dropped, and repeated headings get distinct ids.
    """
    title_m = re.search(r"^# (.+)$", md, re.M)
    title = title_m.group(1).strip() if title_m else doc_id
    intro, *parts = re.split(r"^## ", md, flags=re.M)
    intro = re.sub(r"^# .+$", "", intro, count=1, flags=re.M).strip()
    sections = ([("Overview", intro)] if intro else []) + [
        (head.strip(), body.strip()) for head, _, body in (p.partition("\n") for p in parts)
    ]
    chunks, used = [], set()
    for head, body in sections:
        if not body:
            continue
        cid, n = f"{doc_id}#{_slug(head) or 'section'}", 2
        while cid in used:
            cid, n = f"{doc_id}#{_slug(head) or 'section'}-{n}", n + 1
        used.add(cid)
        chunks.append(Chunk(cid, title, head, body))
    return chunks


def read_article(path: Path) -> str:
    """An article's text, whatever editor saved it.

    utf-8-sig drops the byte-order mark Windows editors add (with it, "# Title" was not seen as the
    title). A file saved as Windows-1252 is read as such instead of stopping startup or /reindex.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        print(f"warning: {path.name} is not UTF-8; reading it as Windows-1252")
        text = raw.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n")


class Embedder:
    """Optional dense retrieval through any OpenAI-compatible /embeddings endpoint.

    Enabled when EMBEDDINGS_MODEL is set (EMBEDDINGS_BASE_URL / EMBEDDINGS_API_KEY optional).
    """

    def __init__(self):
        self.model = os.getenv("EMBEDDINGS_MODEL", "")
        self.base = os.getenv("EMBEDDINGS_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.getenv("EMBEDDINGS_API_KEY", os.getenv("LLM_API_KEY", ""))

    @property
    def enabled(self) -> bool:
        return bool(self.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"authorization": f"Bearer {self.key}"} if self.key else {}
        r = httpx.post(f"{self.base}/embeddings", json={"model": self.model, "input": texts}, headers=headers, timeout=60)
        r.raise_for_status()
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1)


class KnowledgeBase:
    def __init__(self, folder: str | Path, embedder: Embedder | None = None):
        self.folder = Path(folder)
        self.embedder = embedder or Embedder()
        self.reload()

    def reload(self) -> int:
        if not self.folder.is_dir():  # a typo in HELP_CENTER_DIR would otherwise hand off every question
            raise FileNotFoundError(f"help-center folder not found: {self.folder} (check HELP_CENTER_DIR)")
        self.chunks: list[Chunk] = []
        for path in sorted(self.folder.glob("*.md")):
            self.chunks += chunk_markdown(path.stem, read_article(path))
        if not self.chunks:
            print(f"warning: no help-center sections found in {self.folder}; every question will go to a person")
        # title and section are repeated so they weigh more than body text
        self._bm25 = BM25([f"{c.doc_title} {c.section} {c.section} {c.text}" for c in self.chunks])
        self._vectors = []
        if self.embedder.enabled:
            try:
                vectors = self.embedder.embed([f"{c.label}\n{c.text}" for c in self.chunks])
                if len(vectors) != len(self.chunks):  # would pair sections with the wrong vectors
                    raise ValueError(f"got {len(vectors)} embeddings for {len(self.chunks)} sections")
                self._vectors = vectors
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                # keyword search still works; /reindex retries the embeddings later
                print(f"embeddings unavailable, using keyword search only: {exc!r}")
        return len(self.chunks)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """BM25 keyword search, fused with embeddings (reciprocal rank fusion) when enabled."""
        q = set(tokens(query))
        bm = self._bm25.scores(query)
        order = sorted(range(len(self.chunks)), key=lambda i: -bm[i])
        sims: list[float] | None = None
        qv = None
        if self._vectors:
            try:
                qv = self.embedder.embed([query])[0]
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                print(f"query embedding failed, using keyword search only: {exc!r}")
        if qv is not None:
            sims = [_cos(qv, v) for v in self._vectors]
            # reciprocal rank fusion; a section BM25 did not match at all gets no keyword credit
            rank_b = {i: r for r, i in enumerate(order) if bm[i] > 0}
            rank_d = {i: r for r, i in enumerate(sorted(range(len(sims)), key=lambda i: -sims[i]))}

            def rrf(i: int) -> float:
                return (1 / (60 + rank_b[i]) if i in rank_b else 0.0) + 1 / (60 + rank_d[i])

            order = sorted(order, key=lambda i: -rrf(i))
        hits = []
        for i in order[:k]:
            if bm[i] <= 0 and sims is None:
                continue
            c = self.chunks[i]
            words = set(tokens(f"{c.doc_title} {c.section} {c.text}"))
            hits.append(Hit(c, round(bm[i], 3), round(len(q & words) / max(len(q), 1), 2),
                            round(sims[i], 3) if sims else None))
        return hits

    @staticmethod
    def best_sentences(query: str, chunk: Chunk, n: int = 2) -> list[str]:
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", chunk.text) if x.strip()] or [chunk.text]
        bm = BM25(sents)
        ranked = [i for i, _ in bm.top(query, n)] or [0]
        return [sents[i] for i in sorted(ranked)]
