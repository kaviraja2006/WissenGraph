import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import app.pipeline as pipeline_module
from app import main
from app.kb import load_knowledge_base
from app.llm.embed import EmbeddingError
from app.llm.generate import GenerationError
from app.models import Edge
from app.pipeline import Deps
from app.retrieval.expand import Expansion, GraphPath
from app.retrieval.keyword import KnowledgeIndex

SECRET = "sk-default-secret"


class FakeEmbedder:
    model = "fake"

    def __init__(self, error=None):
        self._error = error

    async def embed_query(self, text):
        if self._error:
            raise self._error
        return [1.0]

    async def aclose(self):
        pass


class FakeChroma:
    def __init__(self, hits):
        self._hits = hits

    async def search(self, model, vector, k):
        return self._hits

    async def health(self):
        raise AssertionError


async def fake_expand(neo4j, anchor_ids, max_hops):
    e = Edge(source="pat-event-sourcing", target="trd-eventual-consistency-lag",
             type="CAUSES_TRADEOFF", note="n")
    return Expansion(
        paths=[GraphPath("pat-event-sourcing",
                         ("pat-event-sourcing", "trd-eventual-consistency-lag"), (e,))],
        parent_edges=[],
    )


def fake_tokens(pieces, error=None):
    async def gen(question, subgraph, target, max_tokens, timeout, retries, effort=None,
                  temperature=None, chains=None):
        assert target.api_key == SECRET
        for p in pieces:
            yield p
        if error:
            raise error

    return gen


def parse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        assert name.startswith("event: ") and data.startswith("data: ")
        events.append((name[7:], json.loads(data[6:])))
    return events


@pytest.fixture
def client(blank_settings, monkeypatch):
    blank_settings.default_llm_model = "openrouter/test-model"
    blank_settings.default_llm_api_key = SecretStr(SECRET)
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    monkeypatch.setattr(pipeline_module, "expand", fake_expand)
    monkeypatch.setattr(
        pipeline_module, "stream_tokens",
        fake_tokens(["Event Sourcing ", "[pat-event-sourcing] ", "and [pat-ghost]."]),
    )
    with TestClient(main.app) as c:
        state = c.app.state
        state.deps = Deps(
            blank_settings, KnowledgeIndex(load_knowledge_base()),
            FakeEmbedder(), FakeChroma([("pat-event-sourcing", 0.83)]), object(),
        )
        yield c


def ask(client, question="What is Event Sourcing?", **extra):
    return client.post("/api/query", json={"question": question, **extra})


def test_events_arrive_in_order_with_a_complete_final(client):
    response = ask(client)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse(response.text)
    names = [n for n, _ in events]
    assert names == ["retrieval", "token", "token", "token", "final"]

    retrieval = events[0][1]
    assert any(n["id"] == "pat-event-sourcing" for n in retrieval["subgraph"]["nodes"])
    assert retrieval["telemetry"]["embed_ms"] is not None

    final = events[-1][1]
    assert final["route"] == "graph_rag"
    assert final["answer"] == "Event Sourcing [pat-event-sourcing] and [pat-ghost]."
    assert final["model"] == "openrouter/test-model" and final["key_source"] == "default"
    assert final["invalid_citations"] == ["pat-ghost"]
    cited = {c["node_id"] for c in final["citations"] if c["cited_in_answer"]}
    assert cited == {"pat-event-sourcing"}
    assert final["subgraph"]["nodes"] == retrieval["subgraph"]["nodes"]
    t = final["telemetry"]
    assert t["first_token_ms"] is not None and t["llm_ms"] is not None and t["total_ms"] is not None


def test_the_default_key_never_reaches_the_client(client):
    assert SECRET not in ask(client).text


def test_greeting_sends_a_fixed_reply_without_retrieval(client):
    events = parse(ask(client, "hello").text)
    assert [n for n, _ in events] == ["token", "final"]
    final = events[-1][1]
    assert final["route"] == "small_talk"
    assert final["model"] is None and final["key_source"] is None
    assert final["citations"] == [] and final["subgraph"]["nodes"] == []


def test_off_topic_sends_a_fixed_reply(client):
    client.app.state.deps.chroma = FakeChroma([("pat-saga", 0.5)])
    events = parse(ask(client, "best pizza topping").text)
    assert [n for n, _ in events] == ["token", "final"]
    assert events[-1][1]["route"] == "off_topic"


def test_model_failure_keeps_the_graph_and_ends_with_an_error(client, monkeypatch):
    monkeypatch.setattr(
        pipeline_module, "stream_tokens",
        fake_tokens(["partial "], GenerationError("The model is rate limited right now.")),
    )
    events = parse(ask(client).text)
    assert [n for n, _ in events] == ["retrieval", "token", "error"]
    assert events[-1][1] == {"stage": "llm", "message": "The model is rate limited right now."}


def test_retrieval_failure_is_an_error_event_naming_the_stage(client):
    client.app.state.deps.embedder = FakeEmbedder(EmbeddingError("Embedding rate limit reached"))
    events = parse(ask(client).text)
    assert events == [("error", {"stage": "embed", "message": "Embedding rate limit reached"})]


def test_no_default_model_gives_an_error_after_the_graph(client, blank_settings):
    blank_settings.default_llm_model = None
    events = parse(ask(client).text)
    assert [n for n, _ in events] == ["retrieval", "error"]
    assert events[-1][1]["stage"] == "llm"


def test_rate_limit_returns_429_with_retry_after_and_skips_greetings(blank_settings, monkeypatch):
    blank_settings.rate_limit_per_minute = 2
    blank_settings.default_llm_model = "m"
    blank_settings.default_llm_api_key = SecretStr(SECRET)
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    monkeypatch.setattr(pipeline_module, "expand", fake_expand)
    monkeypatch.setattr(pipeline_module, "stream_tokens", fake_tokens(["ok"]))
    with TestClient(main.app) as c:
        c.app.state.deps = Deps(
            blank_settings, KnowledgeIndex(load_knowledge_base()),
            FakeEmbedder(), FakeChroma([("pat-event-sourcing", 0.83)]), object(),
        )
        for _ in range(5):
            assert ask(c, "hi").status_code == 200  # free: not counted
        assert ask(c).status_code == 200
        assert ask(c).status_code == 200
        third = ask(c)
    assert third.status_code == 429
    assert int(third.headers["retry-after"]) >= 1
    assert "own API key" in third.json()["detail"]


def test_question_length_limit(client, blank_settings):
    response = ask(client, "x" * (blank_settings.max_question_chars + 1))
    assert response.status_code == 422
    assert "too long" in response.json()["detail"]


def test_invalid_requests_are_rejected_before_any_work(client):
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    assert client.post("/api/query", json={"question": "q", "max_hops": 5}).status_code == 422
    assert ask(client, provider="openai", model="gpt").status_code == 422  # without a key header
    assert client.post("/api/query", json={"question": "q", "extra": 1}).status_code == 422


USER_KEY = "sk-user-own-key"


def capture_targets(monkeypatch):
    seen = []

    async def gen(question, subgraph, target, max_tokens, timeout, retries, effort=None,
                  temperature=None, chains=None):
        seen.append((target, effort))
        yield "Event Sourcing [pat-event-sourcing]"

    monkeypatch.setattr(pipeline_module, "stream_tokens", gen)
    return seen


def ask_with_key(client, **extra):
    body = {"question": "What is Event Sourcing?", "provider": "openai", "model": "gpt-5-mini", **extra}
    return client.post("/api/query", json=body, headers={"X-LLM-API-Key": USER_KEY})


def test_a_user_key_answers_with_the_chosen_model_and_never_echoes_the_key(client, monkeypatch):
    seen = capture_targets(monkeypatch)
    response = ask_with_key(client)
    assert response.status_code == 200
    target, effort = seen[0]
    assert target.api_key == USER_KEY and target.source == "user"
    assert target.model == "openai/gpt-5-mini"
    assert effort is None  # the default model's reasoning effort is not forced on other models
    final = parse(response.text)[-1][1]
    assert final["key_source"] == "user" and final["model"] == "openai/gpt-5-mini"
    assert USER_KEY not in response.text and SECRET not in response.text


def test_a_user_key_needs_provider_and_an_approved_model(client, monkeypatch):
    capture_targets(monkeypatch)
    no_model = client.post("/api/query", json={"question": "cqrs"}, headers={"X-LLM-API-Key": USER_KEY})
    assert no_model.status_code == 422 and USER_KEY not in no_model.text
    assert ask_with_key(client, model="gpt-4o-audio-preview").status_code == 422
    assert ask_with_key(client, model="not-a-real-model").status_code == 422


def test_user_key_requests_skip_the_daily_default_key_budget(client, monkeypatch):
    capture_targets(monkeypatch)
    client.app.state.limiter = main.UsageLimiter(100, 1)
    assert ask(client).status_code == 200  # uses the one default-key answer
    assert ask(client).status_code == 429
    assert ask_with_key(client).status_code == 200


def test_provider_and_model_need_a_key(client):
    response = ask(client, provider="openai", model="gpt-x")
    assert response.status_code == 422


def test_a_disconnect_closes_the_model_stream(blank_settings):
    """Closing run_query (what a dropped connection does) must close the model stream."""
    closed = []

    async def tokens(question, subgraph, target, max_tokens, timeout, retries, effort=None,
                     temperature=None, chains=None):
        try:
            for i in range(100):
                yield f"t{i} "
        finally:
            closed.append(True)

    async def run():
        deps = Deps(
            blank_settings, KnowledgeIndex(load_knowledge_base()),
            FakeEmbedder(), FakeChroma([("pat-event-sourcing", 0.83)]), object(),
        )
        from app.llm.generate import LLMTarget

        gen = pipeline_module.run_query("What is Event Sourcing?", 2, deps, LLMTarget("m", "k"))
        async for name, _ in gen:
            if name == "token":
                break
        await gen.aclose()

    orig_expand, orig_tokens = pipeline_module.expand, pipeline_module.stream_tokens
    pipeline_module.expand, pipeline_module.stream_tokens = fake_expand, tokens
    try:
        asyncio.run(run())
    finally:
        pipeline_module.expand, pipeline_module.stream_tokens = orig_expand, orig_tokens
    assert closed == [True]


def test_an_unplanned_failure_becomes_an_error_event_without_details(client, monkeypatch):
    async def boom(*a, **k):
        raise KeyError("secret internals " + SECRET)

    monkeypatch.setattr(pipeline_module, "run_retrieval", boom)
    response = ask(client)
    assert response.status_code == 200
    events = parse(response.text)
    assert [n for n, _ in events] == ["error"]
    assert events[0][1]["stage"] == "server"
    assert "secret internals" not in response.text and SECRET not in response.text


def test_node_route_returns_the_definition_and_both_edge_directions(client):
    r = client.get("/api/nodes/trd-eventual-consistency-lag")
    assert r.status_code == 200
    body = r.json()
    assert body["node"]["id"] == "trd-eventual-consistency-lag"
    assert any(e["type"] == "MITIGATED_BY" for e in body["outgoing"])
    assert any(e["type"] == "CAUSES_TRADEOFF" for e in body["incoming"])
    assert client.get("/api/nodes/pat-does-not-exist").status_code == 404
