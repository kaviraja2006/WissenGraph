"""Try retrieval from the command line (no answer model is called).

    python backend/search.py "If we adopt Event Sourcing with Kafka, what trade-offs occur?"
    python backend/search.py --hops 3 "how do retries cause cascading failures"
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings  # noqa: E402
from app.db.chroma_client import ChromaStore  # noqa: E402
from app.db.neo4j_client import Neo4jClient  # noqa: E402
from app.kb import load_knowledge_base  # noqa: E402
from app.llm.embed import Embedder  # noqa: E402
from app.pipeline import Deps, StageError, run_retrieval  # noqa: E402
from app.retrieval.keyword import KnowledgeIndex  # noqa: E402


def build_deps() -> Deps:
    settings = get_settings()
    return Deps(
        settings=settings,
        index=KnowledgeIndex(load_knowledge_base()),
        embedder=Embedder(settings),
        chroma=ChromaStore(settings),
        neo4j=Neo4jClient(settings),
    )


async def main(question: str, hops: int, as_json: bool) -> int:
    deps = build_deps()
    try:
        result = await run_retrieval(question, hops, deps)
    except StageError as exc:
        print(f"[{exc.stage}] {exc.message}", file=sys.stderr)
        return 1
    finally:
        await deps.neo4j.close()
        await deps.embedder.aclose()

    if as_json:
        print(json.dumps({"route": result.route, "subgraph": result.subgraph.model_dump(mode="json")}, indent=2))
        return 0

    sim = f"{result.best_similarity:.3f}" if result.best_similarity is not None else "-"
    print(f"route={result.route}  best_similarity={sim}")
    if result.reply:
        print(f"reply ({result.reply_kind}): {result.reply}")
    for n in result.subgraph.nodes:
        print(f"  {n.role:<8} {n.score:5.3f}  {n.id}  ({n.title})")
    for e in result.subgraph.edges:
        print(f"  edge     {e.source} -{e.type.value}-> {e.target}")
    for c in result.neighbors:
        print(f"  insight  {c.node_id} {c.relation.value} {c.connected_to}")
    print("telemetry:", {k: v for k, v in result.telemetry.model_dump().items() if v is not None})
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--hops", type=int, choices=(2, 3), default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.question, args.hops, args.json)))
