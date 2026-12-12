"""Measure routing accuracy and help-center retrieval on sample_data/eval.jsonl.

Each question runs in a fresh session. 'section' questions also check retrieval hit@1 and hit@3.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import SupportAgent  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.store import Store  # noqa: E402

kb = KnowledgeBase(ROOT / "sample_data" / "help_center")
agent = SupportAgent(kb, Store(":memory:", ROOT / "sample_data" / "orders.csv"), LLMClient())
cases = [json.loads(l) for l in (ROOT / "sample_data" / "eval.jsonl").read_text().splitlines() if l.strip()]

route_ok = hit1 = hit3 = n_ret = 0
misses = []
for i, c in enumerate(cases):
    r = agent.handle(f"eval-{i}", c["q"])
    if r.action == c["action"]:
        route_ok += 1
    else:
        misses.append(f"route  {c['q']!r}: expected {c['action']}, got {r.action}")
    if "section" in c:
        n_ret += 1
        ids = [h.chunk.id for h in kb.search(c["q"], 3)]
        hit1 += bool(ids and ids[0] == c["section"])
        hit3 += c["section"] in ids
        if not ids or ids[0] != c["section"]:
            misses.append(f"top-1  {c['q']!r}: expected {c['section']}, got {ids[:1]}")

print(f"backend: {agent.llm.config.provider}")
print(f"routing accuracy: {route_ok}/{len(cases)} = {route_ok / len(cases):.0%}")
print(f"retrieval hit@1:  {hit1}/{n_ret} = {hit1 / n_ret:.0%}")
print(f"retrieval hit@3:  {hit3}/{n_ret} = {hit3 / n_ret:.0%}")
if misses:
    print("\nmisses:\n  " + "\n  ".join(misses))
