"""Runs and times the query stages. This stage covers routing and retrieval."""

import asyncio
import logging
import time
from dataclasses import dataclass, field

from app.config import Settings
from app.db.chroma_client import ChromaStore, ChromaStoreError
from app.db.neo4j_client import Neo4jClient
from app.llm.embed import Embedder, EmbeddingError
from app.models import NeighborInsight, Route, Subgraph, Telemetry
from app.retrieval import router
from app.retrieval.anchors import FusedHit, reciprocal_rank_fusion, select_anchors
from app.retrieval.expand import expand
from app.retrieval.keyword import KnowledgeIndex
from app.retrieval.rank import rank

logger = logging.getLogger(__name__)


class StageError(RuntimeError):
    """A stage failed. `stage` and `message` map directly onto the SSE `error` event."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message


@dataclass
class Deps:
    settings: Settings
    index: KnowledgeIndex
    embedder: Embedder
    chroma: ChromaStore
    neo4j: Neo4jClient


@dataclass
class RetrievalResult:
    route: Route
    reply: str | None = None  # fixed text for small_talk and off_topic
    reply_kind: str | None = None
    subgraph: Subgraph = field(default_factory=Subgraph)
    neighbors: list[NeighborInsight] = field(default_factory=list)
    anchors: list[FusedHit] = field(default_factory=list)
    matches: list[FusedHit] = field(default_factory=list)
    best_similarity: float | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def _timed(coro) -> tuple[object, float]:
    start = time.perf_counter()
    value = await coro
    return value, _ms(start)


async def _cancel(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def run_retrieval(question: str, max_hops: int, deps: Deps) -> RetrievalResult:
    """Route the message, then (for graph_rag) find anchors, expand, and rank."""
    s = deps.settings
    t = Telemetry()
    started = time.perf_counter()

    # Stage 0: rule check, before any API call.
    step = time.perf_counter()
    decision = router.check_rules(question)
    t.route_ms = _ms(step)
    if decision is not None:
        t.total_ms = _ms(started)
        return RetrievalResult(
            route=decision.route, reply=decision.reply, reply_kind=decision.kind, telemetry=t
        )

    # Stage 1: vector and keyword search. Chroma and BM25 run in worker threads.
    async def keyword_search() -> tuple[list[str], list[str], float]:
        # Built inside the task so cancelling it early leaves no un-awaited coroutine.
        start = time.perf_counter()
        ids, titles = await asyncio.to_thread(
            deps.index.keyword_search, question, s.keyword_top_k
        )
        return ids, titles, _ms(start)

    keyword_task = asyncio.create_task(keyword_search())
    try:
        vector, t.embed_ms = await _timed(deps.embedder.embed_query(question))
        vector_hits, t.vector_ms = await _timed(
            deps.chroma.search(deps.embedder.model, vector, s.vector_top_k)
        )
    except EmbeddingError as exc:
        await _cancel(keyword_task)
        raise StageError("embed", str(exc)) from None
    except ChromaStoreError as exc:
        await _cancel(keyword_task)
        raise StageError("vector", str(exc)) from None
    keyword_ids, title_ids, t.keyword_ms = await keyword_task

    # Relevance check on the raw best similarity (not the fused score).
    step = time.perf_counter()
    best_similarity = vector_hits[0][1] if vector_hits else None
    relevant = router.is_relevant(best_similarity, bool(title_ids), s.relevance_threshold)
    t.route_ms = round((t.route_ms or 0.0) + _ms(step), 1)
    if not relevant:
        off = router.off_topic()
        t.total_ms = _ms(started)
        return RetrievalResult(
            route=off.route,
            reply=off.reply,
            reply_kind=off.kind,
            best_similarity=best_similarity,
            telemetry=t,
        )

    fused = reciprocal_rank_fusion(vector_hits, keyword_ids, s.rrf_k)
    anchors, matches = select_anchors(
        fused, title_ids, s.anchor_count, s.text_match_count
    )

    # Stage 2: expansion.
    try:
        expansion, t.graph_ms = await _timed(
            expand(deps.neo4j, [a.node_id for a in anchors], max_hops)
        )
    except Exception as exc:  # driver errors vary; report a stage, log the detail
        logger.warning("Graph expansion failed", exc_info=True)
        raise StageError("graph", f"The graph database could not be queried ({type(exc).__name__})") from None

    # Stage 3: ranking.
    step = time.perf_counter()
    ranked = rank(anchors, matches, expansion, deps.index.nodes, s)
    t.rank_ms = _ms(step)
    t.total_ms = _ms(started)

    return RetrievalResult(
        route="graph_rag",
        subgraph=ranked.subgraph,
        neighbors=ranked.neighbors,
        anchors=anchors,
        matches=matches,
        best_similarity=best_similarity,
        telemetry=t,
    )

