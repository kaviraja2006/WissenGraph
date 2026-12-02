"""Runs and times the query stages: routing, retrieval, then the streamed answer."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

from app.config import Settings
from app.db.chroma_client import ChromaStore, ChromaStoreError
from app.db.neo4j_client import Neo4jClient
from app.llm.embed import Embedder, EmbeddingError
from app.llm.generate import GenerationError, LLMTarget, build_citations, stream_tokens
from app.models import GraphRAGResponse, NeighborInsight, Route, Subgraph, Telemetry
from app.retrieval import router
from app.retrieval.anchors import FusedHit, reciprocal_rank_fusion, select_anchors
from app.retrieval.expand import expand
from app.retrieval.keyword import KnowledgeIndex
from app.retrieval.rank import Chain, rank, supplement_insights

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
    chains: list[Chain] = field(default_factory=list)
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

    fused = reciprocal_rank_fusion(
        vector_hits, keyword_ids, s.rrf_k, s.vector_weight, s.keyword_weight
    )
    anchors, matches = select_anchors(
        fused, title_ids, s.anchor_count, s.text_match_count,
        levels={i: n.level for i, n in deps.index.nodes.items()},
        min_similarity=s.min_hit_similarity,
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
    ranked = rank(anchors, matches, expansion, deps.index.nodes, s, deps.index.degree)
    insights = supplement_insights(
        ranked.neighbors, ranked.subgraph, deps.index.outgoing, deps.index.incoming,
        deps.index.nodes, s.edge_weights,
    )
    t.rank_ms = _ms(step)
    t.total_ms = _ms(started)

    return RetrievalResult(
        route="graph_rag",
        subgraph=ranked.subgraph,
        neighbors=insights,
        chains=ranked.chains,
        anchors=anchors,
        matches=matches,
        best_similarity=best_similarity,
        telemetry=t,
    )


# --- full query: yields (event name, data) for the SSE route ----------------------

Event = tuple[str, dict]


def _error(stage: str, message: str) -> Event:
    return "error", {"stage": stage, "message": message}


def _final(response: GraphRAGResponse) -> Event:
    return "final", response.model_dump(mode="json")


async def run_query(
    question: str, max_hops: int, deps: Deps, target: LLMTarget | None
) -> AsyncIterator[Event]:
    """The query stream. A failure nobody planned for still ends in a readable `error` event
    (details go to the server log), so the browser never just sees a dropped connection."""
    inner = _run_query(question, max_hops, deps, target)
    try:
        async with aclosing(inner):
            async for event in inner:
                yield event
    except Exception:  # cancellation and generator exit are BaseExceptions and pass through
        logger.exception("Unexpected failure while answering")
        yield _error("server", "Something went wrong on the server. Please try again.")


async def _run_query(
    question: str, max_hops: int, deps: Deps, target: LLMTarget | None
) -> AsyncIterator[Event]:
    """retrieval -> token* -> final, or an error event at the point of failure.

    Whatever was already sent stays valid: if the model fails, the graph has been shown.
    """
    started = time.perf_counter()
    try:
        result = await run_retrieval(question, max_hops, deps)
    except StageError as exc:
        yield _error(exc.stage, exc.message)
        return
    t = result.telemetry

    if result.route != "graph_rag":
        yield "token", {"text": result.reply}
        yield _final(GraphRAGResponse(route=result.route, answer=result.reply or "", telemetry=t))
        return

    yield "retrieval", {
        "subgraph": result.subgraph.model_dump(mode="json"),
        "telemetry": t.model_dump(exclude_none=True),
    }

    if target is None:
        yield _error("llm", "No answer model is configured on the server (DEFAULT_LLM_MODEL).")
        return

    parts: list[str] = []
    llm_started = time.perf_counter()
    s = deps.settings
    try:
        async with aclosing(
            stream_tokens(
                question, result.subgraph, target, s.max_output_tokens,
                s.llm_timeout_seconds, s.llm_num_retries,
                s.llm_reasoning_effort if target.source == "default" else None,
                s.llm_temperature, result.chains,
            )
        ) as tokens:
            async for piece in tokens:
                if not parts:
                    t.first_token_ms = _ms(started)
                parts.append(piece)
                yield "token", {"text": piece}
    except GenerationError as exc:
        yield _error("llm", str(exc))
        return

    answer = "".join(parts)
    t.llm_ms = _ms(llm_started)
    t.total_ms = _ms(started)
    citations, invalid = build_citations(answer, result.subgraph)
    yield _final(
        GraphRAGResponse(
            route="graph_rag",
            answer=answer,
            model=target.model,
            key_source=target.source,
            citations=citations,
            neighbors=result.neighbors,
            subgraph=result.subgraph,
            telemetry=t,
            invalid_citations=invalid,
        )
    )
