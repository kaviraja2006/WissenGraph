import asyncio
from types import SimpleNamespace

import litellm
import pytest

from app.llm import generate
from app.llm.generate import (
    GenerationError,
    LLMTarget,
    build_citations,
    build_messages,
    cited_ids,
    describe_error,
    stream_tokens,
)
from app.models import Edge, Subgraph, SubgraphNode
from app.retrieval.rank import Chain

SECRET = "sk-super-secret-key"
TARGET = LLMTarget(model="openrouter/x", api_key=SECRET)


def sg_node(id_: str, role: str, level: int = 2, score: float = 0.5) -> SubgraphNode:
    return SubgraphNode(
        id=id_, title=id_.split("-", 1)[1].title(), level=level, domain="D",
        summary="s", description=f"description of {id_}", role=role, score=score,
    )


SUBGRAPH = Subgraph(
    nodes=[
        sg_node("pat-a", "anchor", score=1.0),
        sg_node("trd-t", "primary", 4, 0.7),
        sg_node("pat-m", "match", 2, 0.4),
        sg_node("pat-n", "neighbor", 2, 0.3),
        sg_node("dom-d", "context", 1, 0.0),
    ],
    edges=[Edge(source="pat-a", target="trd-t", type="CAUSES_TRADEOFF", note="replay lag")],
)


# --- prompt --------------------------------------------------------------------


def test_prompt_is_tiered_by_role():
    system, user = build_messages("Why is it slow?", SUBGRAPH)
    assert system["role"] == "system" and "ONLY" in system["content"]
    assert "Prioritize" in system["content"]
    text = user["content"]
    for node_id in ("pat-a", "trd-t"):  # anchor and primary: full description
        assert f"description of {node_id}" in text
    for node_id in ("pat-m", "pat-n"):  # match and neighbor: id and short summary only
        assert f"[{node_id}]" in text and f"description of {node_id}" not in text
    assert "domain: D" in text  # the domain is inline
    assert "[dom-d]" not in text  # parent domains are not listed as concepts
    assert "[pat-a] A --CAUSES_TRADEOFF--> [trd-t] T: replay lag" in text
    assert text.endswith("Question: Why is it slow?")


def test_part_of_edges_stay_out_of_the_prompt():
    sg = SUBGRAPH.model_copy(update={"edges": [
        *SUBGRAPH.edges, Edge(source="pat-a", target="dom-d", type="PART_OF", note="hierarchy"),
    ]})
    text = build_messages("q", sg)[1]["content"]
    assert "PART_OF" not in text and "hierarchy" not in text


def test_reasoning_chains_are_written_in_walk_order():
    chain = Chain(
        ("pat-a", "trd-t", "pat-m"),
        (
            Edge(source="pat-a", target="trd-t", type="CAUSES_TRADEOFF", note="n"),
            Edge(source="pat-m", target="trd-t", type="MITIGATED_BY", note="n"),
        ),
    )
    text = build_messages("q", SUBGRAPH, [chain])[1]["content"]
    assert "Reasoning chains" in text
    assert "[pat-a] A --CAUSES_TRADEOFF--> [trd-t] T <--MITIGATED_BY-- [pat-m] M" in text
    assert "Reasoning chains" not in build_messages("q", SUBGRAPH)[1]["content"]


def test_temperature_is_passed_only_when_set(monkeypatch):
    calls = patch_completion(monkeypatch, FakeStream([chunk("x")]))
    collect(stream_tokens("q", SUBGRAPH, TARGET, 10))
    assert "temperature" not in calls[0]
    calls2 = patch_completion(monkeypatch, FakeStream([chunk("x")]))
    collect(stream_tokens("q", SUBGRAPH, TARGET, 10, 30, 1, None, 0.1))
    assert calls2[0]["temperature"] == 0.1


def test_prompt_without_edges_says_so():
    text = build_messages("q", Subgraph(nodes=SUBGRAPH.nodes[:1]))[1]["content"]
    assert "- (none)" in text


# --- citations -----------------------------------------------------------------


def test_cited_ids_handles_lists_adjacent_and_repeated_brackets():
    text = "A [pat-a] then [trd-t, pat-m]; also [pat-a][dom-d] and [not an id] and [x]."
    assert cited_ids(text) == ["pat-a", "trd-t", "pat-m", "dom-d"]


def test_unknown_ids_are_invalid_and_not_cited():
    citations, invalid = build_citations("see [pat-a] and [pat-ghost]", SUBGRAPH)
    assert invalid == ["pat-ghost"]
    cited = {c.node_id for c in citations if c.cited_in_answer}
    assert cited == {"pat-a"}
    assert "pat-ghost" not in {c.node_id for c in citations}


def test_citations_cover_closest_matches_even_when_uncited():
    citations, invalid = build_citations("no citations here", SUBGRAPH)
    assert invalid == []
    assert {c.node_id for c in citations} == {"pat-a", "trd-t", "pat-m"}
    assert not any(c.cited_in_answer for c in citations)


def test_a_cited_neighbor_is_included():
    citations, _ = build_citations("[pat-n]", SUBGRAPH)
    assert {c.node_id: c.cited_in_answer for c in citations}["pat-n"] is True


# --- streaming -----------------------------------------------------------------


def chunk(content=None, reasoning=None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def __aiter__(self):
        async def gen():
            for c in self._chunks:
                yield c

        return gen()

    async def aclose(self):
        self.closed = True


def collect(coro_gen):
    async def run():
        return [p async for p in coro_gen]

    return asyncio.run(run())


def patch_completion(monkeypatch, stream=None, error=None):
    calls = []

    async def fake(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return stream

    monkeypatch.setattr(generate.litellm, "acompletion", fake)
    return calls


def test_tokens_stream_and_reasoning_is_never_shown(monkeypatch):
    stream = FakeStream([chunk(reasoning="thinking..."), chunk("Hel"), SimpleNamespace(choices=[]), chunk("lo")])
    calls = patch_completion(monkeypatch, stream)
    assert collect(stream_tokens("q", SUBGRAPH, TARGET, 500, 30, 2)) == ["Hel", "lo"]
    assert stream.closed
    [kw] = calls
    assert kw["model"] == "openrouter/x" and kw["api_key"] == SECRET
    assert kw["stream"] is True and kw["max_tokens"] == 500
    assert kw["timeout"] == 30 and kw["num_retries"] == 2


def test_the_key_is_passed_per_call_not_stored_globally(monkeypatch):
    patch_completion(monkeypatch, FakeStream([chunk("x")]))
    collect(stream_tokens("q", SUBGRAPH, TARGET, 10))
    assert SECRET not in repr(TARGET)
    assert getattr(litellm, "api_key", None) != SECRET


def test_empty_output_is_an_error(monkeypatch):
    patch_completion(monkeypatch, FakeStream([chunk(reasoning="only thoughts")]))
    with pytest.raises(GenerationError, match="no text"):
        collect(stream_tokens("q", SUBGRAPH, TARGET, 10))


@pytest.mark.parametrize(
    "exc, expected",
    [
        (litellm.AuthenticationError(SECRET, "openrouter", "m"), "rejected"),
        (litellm.RateLimitError(SECRET, "openrouter", "m"), "rate limited"),
        (litellm.Timeout(SECRET, "m", "openrouter"), "too long"),
        (litellm.NotFoundError(SECRET, "m", "openrouter"), "not found"),
        (litellm.ServiceUnavailableError(SECRET, "openrouter", "m"), "unavailable"),
        (RuntimeError(SECRET), "RuntimeError"),
    ],
)
def test_errors_are_readable_and_never_contain_the_key(monkeypatch, exc, expected):
    patch_completion(monkeypatch, error=exc)
    with pytest.raises(GenerationError) as err:
        collect(stream_tokens("q", SUBGRAPH, TARGET, 10))
    assert expected in str(err.value)
    assert SECRET not in str(err.value)


def test_error_text_names_whose_key_failed():
    exc = litellm.AuthenticationError("x", "openrouter", "m")
    assert "Your API key" in describe_error(exc, LLMTarget("m", "k", "user"))
    assert "server's" in describe_error(exc, TARGET)


def test_closing_the_generator_closes_the_provider_stream(monkeypatch):
    stream = FakeStream([chunk("a"), chunk("b"), chunk("c")])
    patch_completion(monkeypatch, stream)

    async def run():
        gen = stream_tokens("q", SUBGRAPH, TARGET, 10)
        assert await gen.__anext__() == "a"
        await gen.aclose()  # what a browser disconnect does

    asyncio.run(run())
    assert stream.closed


def test_context_nodes_are_not_sent_as_concepts():
    node = sg_node("dom-d", "context", 1, 0.0).model_copy(
        update={"summary": "SHORT", "description": "A VERY LONG DESCRIPTION"}
    )
    text = build_messages("q", Subgraph(nodes=[node]))[1]["content"]
    assert "SHORT" not in text and "VERY LONG" not in text


def test_a_partial_subgraph_does_not_break_the_prompt():
    partial = Subgraph(nodes=SUBGRAPH.nodes[:1], edges=SUBGRAPH.edges)
    text = build_messages("q", partial)[1]["content"]
    assert "[pat-a]" in text and "CAUSES_TRADEOFF" not in text  # the edge's other end is missing


def test_reasoning_effort_is_passed_only_when_set(monkeypatch):
    calls = patch_completion(monkeypatch, FakeStream([chunk("x")]))
    collect(stream_tokens("q", SUBGRAPH, TARGET, 10))
    assert "reasoning_effort" not in calls[0]
    calls2 = patch_completion(monkeypatch, FakeStream([chunk("x")]))
    collect(stream_tokens("q", SUBGRAPH, TARGET, 10, 30, 1, "low"))
    assert calls2[0]["reasoning_effort"] == "low"
