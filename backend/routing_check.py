"""Run data/routing_cases.json through the router and suggest a RELEVANCE_THRESHOLD.

    python backend/routing_check.py

Uses the embedding API (one call per case that passes the rule check) and ChromaDB.
Neo4j and the answer model are not called.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import ROOT_DIR, get_settings  # noqa: E402
from app.db.chroma_client import ChromaStore  # noqa: E402
from app.kb import load_knowledge_base  # noqa: E402
from app.llm.embed import Embedder, EmbeddingError  # noqa: E402
from app.retrieval import router  # noqa: E402
from app.retrieval.keyword import KnowledgeIndex  # noqa: E402

CASES = ROOT_DIR / "data" / "routing_cases.json"


async def main() -> int:
    settings = get_settings()
    index = KnowledgeIndex(load_knowledge_base())
    embedder, chroma = Embedder(settings), ChromaStore(settings)
    cases = json.loads(CASES.read_text(encoding="utf-8"))

    gate = asyncio.Semaphore(5)  # enough to be quick, few enough to avoid 429s

    async def route(case):
        message = case["message"]
        decision = router.check_rules(message)
        if decision is not None:
            return case, decision.route, decision.kind, None, False
        async with gate:
            vector = await embedder.embed_query(message)
        hits = await chroma.search(embedder.model, vector, settings.vector_top_k)
        sim = hits[0][1] if hits else None
        title_hit = bool(index.title_match_ids(message))
        relevant = router.is_relevant(sim, title_hit, settings.relevance_threshold)
        return case, "graph_rag" if relevant else "off_topic", None, sim, title_hit

    try:
        rows = await asyncio.gather(*(route(c) for c in cases))
    except EmbeddingError as exc:
        print(f"Embedding failed: {exc}", file=sys.stderr)
        return 1
    finally:
        await embedder.aclose()

    threshold = settings.relevance_threshold
    shown = threshold if threshold is not None else router.DEFAULT_RELEVANCE_THRESHOLD
    print(f"threshold in use: {shown}\n")
    wrong = 0
    for case, route, kind, sim, title_hit in rows:
        ok = route == case["expected_route"] and (
            "expected_kind" not in case or kind == case["expected_kind"]
        )
        wrong += not ok
        s = f"{sim:.3f}" if sim is not None else "  -  "
        print(f"{'ok  ' if ok else 'FAIL'} {route:<10} sim={s} title={'Y' if title_hit else '-'}  {case['message'][:70]}")

    # Messages decided by the vector score alone (no title match, no rule hit).
    scored = [(c, s) for c, _, _, s, t in rows if s is not None and not t]
    relevant = [s for c, s in scored if c["expected_route"] == "graph_rag"]
    irrelevant = [s for c, s in scored if c["expected_route"] == "off_topic"]
    print(f"\n{len(rows) - wrong}/{len(rows)} routed as expected")
    if relevant and irrelevant:
        low, high = max(irrelevant), min(relevant)
        print(f"off-topic max similarity {low:.3f}; on-topic (no title match) min {high:.3f}")
        if low < high:
            print(f"a threshold between {low:.3f} and {high:.3f} separates them; midpoint {(low + high) / 2:.2f}")
        else:
            print("the score bands overlap: no single threshold separates them")
    return 1 if wrong else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(main()))
