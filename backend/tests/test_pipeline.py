import asyncio

import pytest

from app.kb import load_knowledge_base
from app.llm.embed import EmbeddingError
from app.pipeline import Deps, StageError, run_retrieval
from app.retrieval.expand import Expansion, GraphPath
from app.retrieval.keyword import KnowledgeIndex
from app.models import Edge
import app.pipeline as pipeline_module


class Boom(AssertionError):
    """Raised when a stage that must not run is called."""


class ForbiddenEmbedder:
    model = "fake"

    async def embed_query(self, text):
        raise Boom("embedding API called")


class FakeEmbedder:
    model = "fake"

    def __init__(self, error: Exception | None = None):
        self.calls = 0
        self._error = error

    async def embed_query(self, text):
        self.calls += 1
        if self._error:
            raise self._error
        return [1.0, 0.0]


class FakeChroma:
    def __init__(self, hits):
        self._hits = hits
        self.calls = 0

    async def search(self, model, vector, k):
        self.calls += 1
        return self._hits


class ForbiddenNeo4j:
    def session(self):
        raise Boom("Neo4j called")


@pytest.fixture(scope="module")
def index():
    return KnowledgeIndex(load_knowledge_base())


def deps(blank_settings, index, embedder, chroma, neo4j=None) -> Deps:
    return Deps(blank_settings, index, embedder, chroma, neo4j or ForbiddenNeo4j())


def run(question, d, hops=2):
    return asyncio.run(run_retrieval(question, hops, d))


def test_greeting_makes_no_api_call(blank_settings, index):
    d = deps(blank_settings, index, ForbiddenEmbedder(), FakeChroma([]))
    result = run("hello!", d)
    assert result.route == "small_talk"
    assert result.reply and result.reply_kind == "greeting"
    assert result.subgraph.nodes == [] and result.neighbors == []
    assert d.chroma.calls == 0
    assert result.telemetry.embed_ms is None and result.telemetry.graph_ms is None
    assert result.telemetry.route_ms is not None


def test_crisis_message_makes_no_api_call(blank_settings, index):
    result = run("I want to kill myself", deps(blank_settings, index, ForbiddenEmbedder(), FakeChroma([])))
    assert result.route == "off_topic" and result.reply_kind == "crisis"


def test_off_topic_skips_neo4j_and_the_llm(blank_settings, index):
    d = deps(blank_settings, index, FakeEmbedder(), FakeChroma([("pat-saga", 0.55)]))
    result = run("best pizza topping", d)
    assert result.route == "off_topic"
    assert result.reply_kind == "off_topic"
    assert result.best_similarity == 0.55
    assert result.subgraph.nodes == []
    assert result.telemetry.graph_ms is None and result.telemetry.rank_ms is None
    assert result.telemetry.embed_ms is not None


def test_a_named_concept_overrides_low_similarity(blank_settings, index):
    class OneHop:
        def session(self):
            raise Boom("reached the graph stage")  # proves we got past the relevance check

    d = deps(blank_settings, index, FakeEmbedder(), FakeChroma([("pat-cqrs", 0.40)]), OneHop())
    with pytest.raises(StageError) as err:
        run("cqrs", d)
    assert err.value.stage == "graph"


def test_threshold_setting_is_respected(blank_settings, index):
    blank_settings.relevance_threshold = 0.95
    d = deps(blank_settings, index, FakeEmbedder(), FakeChroma([("pat-saga", 0.90)]))
    assert run("something vague and unrelated", d).route == "off_topic"


def test_embedding_failure_becomes_a_stage_error(blank_settings, index):
    d = deps(blank_settings, index, FakeEmbedder(EmbeddingError("rate limit")), FakeChroma([]))
    with pytest.raises(StageError) as err:
        run("what is CQRS", d)
    assert err.value.stage == "embed"
    assert err.value.message == "rate limit"


def test_graph_route_returns_ranked_subgraph_and_timings(blank_settings, index, monkeypatch):
    async def fake_expand(neo4j, anchor_ids, max_hops):
        assert max_hops == 3
        assert "pat-event-sourcing" in anchor_ids
        e = Edge(source="pat-event-sourcing", target="trd-eventual-consistency-lag",
                 type="CAUSES_TRADEOFF", note="n")
        return Expansion(
            paths=[GraphPath("pat-event-sourcing",
                             ("pat-event-sourcing", "trd-eventual-consistency-lag"), (e,))],
            parent_edges=[],
        )

    monkeypatch.setattr(pipeline_module, "expand", fake_expand)
    d = deps(
        blank_settings, index, FakeEmbedder(),
        FakeChroma([("pat-event-sourcing", 0.83), ("pat-cqrs", 0.75)]),
    )
    result = run("What are the trade-offs of Event Sourcing with Kafka?", d, hops=3)

    assert result.route == "graph_rag"
    roles = {n.id: n.role for n in result.subgraph.nodes}
    assert roles["pat-event-sourcing"] == "anchor"
    assert roles["cmp-message-broker"] == "anchor"  # "Kafka" is an exact alias
    assert roles["trd-eventual-consistency-lag"] == "primary"
    assert len(result.subgraph.nodes) <= blank_settings.max_subgraph_nodes
    t = result.telemetry
    for stage in ("route_ms", "embed_ms", "vector_ms", "keyword_ms", "graph_ms", "rank_ms", "total_ms"):
        assert getattr(t, stage) is not None, stage


def test_graph_failure_is_reported_without_driver_details(blank_settings, index, monkeypatch):
    async def failing(neo4j, anchor_ids, max_hops):
        raise RuntimeError("bolt://secret-host password=hunter2")

    monkeypatch.setattr(pipeline_module, "expand", failing)
    d = deps(blank_settings, index, FakeEmbedder(), FakeChroma([("pat-cqrs", 0.9)]))
    with pytest.raises(StageError) as err:
        run("what is cqrs", d)
    assert err.value.stage == "graph"
    assert "hunter2" not in err.value.message and "secret-host" not in err.value.message


def test_concurrent_requests_do_not_block_each_other(blank_settings, index):
    """A slow embedding call in one request must not stall another."""

    class SlowEmbedder(FakeEmbedder):
        async def embed_query(self, text):
            await asyncio.sleep(0.3)
            return [1.0, 0.0]

    async def both():
        slow = deps(blank_settings, index, SlowEmbedder(), FakeChroma([("pat-saga", 0.1)]))
        fast = deps(blank_settings, index, ForbiddenEmbedder(), FakeChroma([]))
        slow_task = asyncio.create_task(run_retrieval("best pizza topping", 2, slow))
        await asyncio.sleep(0.05)
        started = asyncio.get_running_loop().time()
        await run_retrieval("hi", 2, fast)
        quick = asyncio.get_running_loop().time() - started
        await slow_task
        return quick

    assert asyncio.run(both()) < 0.2
