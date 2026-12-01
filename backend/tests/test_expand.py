import asyncio

import pytest

from app.retrieval.expand import expand, paths_query


def test_hop_limit_is_inserted_only_for_allowed_values():
    assert "*1..2]" in paths_query(2)
    assert "*1..3]" in paths_query(3)
    for bad in (1, 4, 0, "2; MATCH (n) DETACH DELETE n", None):
        with pytest.raises(ValueError):
            paths_query(bad)


def test_the_walk_follows_meaning_edges_in_both_directions_and_never_part_of():
    q = paths_query(2)
    assert "DEPENDS_ON|CAUSES_TRADEOFF|MITIGATED_BY|ALTERNATIVE_TO" in q
    assert "PART_OF" not in q
    assert "->" not in q and "<-" not in q  # undirected
    assert "$anchor_ids" in q and "$limit" in q


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def __aiter__(self):
        async def gen():
            for row in self._rows:
                yield FakeRecord(row)

        return gen()


class FakeRecord:
    def __init__(self, row):
        self._row = row

    def data(self):
        return self._row


class FakeSession:
    def __init__(self, calls, parents):
        self._calls, self._parents = calls, parents

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, query, **params):
        self._calls.append((query, params))
        if "PART_OF" in query:
            return FakeResult(self._parents)
        return FakeResult(
            [
                {
                    "anchor_id": a,
                    "node_ids": [a, "trd-x"],
                    "edges": [
                        {"source": a, "target": "trd-x", "type": "CAUSES_TRADEOFF", "note": "n"}
                    ],
                }
                for a in params["anchor_ids"]
            ]
        )


class FakeNeo4j:
    def __init__(self, parents):
        self.calls = []
        self.sessions = 0
        self._parents = parents

    def session(self):
        self.sessions += 1
        return FakeSession(self.calls, self._parents)


def test_expand_uses_one_session_and_two_queries():
    part_of = {"source": "pat-a", "target": "dom-d", "type": "PART_OF", "note": "n"}
    neo4j = FakeNeo4j([part_of])
    result = asyncio.run(expand(neo4j, ["pat-a", "pat-b"], max_hops=3, path_limit=50))

    assert neo4j.sessions == 1 and len(neo4j.calls) == 2
    assert [p.anchor_id for p in result.paths] == ["pat-a", "pat-b"]
    assert result.paths[0].node_ids == ("pat-a", "trd-x")
    assert result.paths[0].edges[0].type.value == "CAUSES_TRADEOFF"
    assert [e.type.value for e in result.parent_edges] == ["PART_OF"]

    (walk, walk_params), (_, parent_params) = neo4j.calls
    assert walk_params == {"anchor_ids": ["pat-a", "pat-b"], "limit": 50}
    assert "UNWIND $anchor_ids" in walk
    assert parent_params["ids"] == sorted(["pat-a", "pat-b", "trd-x"])


def test_no_anchors_means_no_queries():
    neo4j = FakeNeo4j([])
    assert asyncio.run(expand(neo4j, [], max_hops=2)).paths == []
    assert neo4j.sessions == 0


def test_expand_rejects_a_bad_hop_count_before_touching_the_database():
    neo4j = FakeNeo4j([])
    with pytest.raises(ValueError):
        asyncio.run(expand(neo4j, ["pat-a"], max_hops=5))
    assert neo4j.calls == []


def test_a_dropped_connection_is_retried_once_and_a_second_failure_is_raised():
    from neo4j.exceptions import SessionExpired

    class Flaky:
        def __init__(self, failures):
            self.failures, self.attempts = failures, 0

        def session(self):
            self.attempts += 1
            if self.attempts <= self.failures:
                raise SessionExpired("defunct connection")
            return FakeSession([], [])

    ok = Flaky(1)
    assert asyncio.run(expand(ok, ["pat-a"], 2)).paths is not None and ok.attempts == 2
    bad = Flaky(2)
    with pytest.raises(SessionExpired):
        asyncio.run(expand(bad, ["pat-a"], 2))
    assert bad.attempts == 2
