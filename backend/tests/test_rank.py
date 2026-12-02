import pytest

from app.models import Edge, Node
from app.retrieval.anchors import FusedHit
from app.retrieval.expand import Expansion, GraphPath
from app.retrieval.rank import rank

PREFIX = {1: "dom", 2: "pat", 3: "cmp", 4: "trd"}


def node(slug: str, level: int = 2) -> Node:
    return Node(
        id=f"{PREFIX[level]}-{slug}", title=slug.title(), level=level, domain="D",
        summary=f"about {slug}", description="d",
    )


def edge(src: str, typ: str, dst: str) -> Edge:
    return Edge(source=src, target=dst, type=typ, note="why")


def path(anchor: str, ids: list[str], types: list[str]) -> GraphPath:
    return GraphPath(
        anchor_id=anchor,
        node_ids=tuple(ids),
        edges=tuple(edge(ids[i], t, ids[i + 1]) for i, t in enumerate(types)),
    )


def hit(node_id: str, score: float) -> FusedHit:
    return FusedHit(node_id=node_id, score=score)


NODES = {
    n.id: n
    for n in [
        node("d", 1), node("a"), node("t", 4), node("b"), node("c", 3), node("far"),
        node("m"), node("other"),
    ]
}


def expansion(parents=()) -> Expansion:
    return Expansion(
        paths=[
            path("pat-a", ["pat-a", "trd-t"], ["CAUSES_TRADEOFF"]),
            path("pat-a", ["pat-a", "trd-t", "pat-b"], ["CAUSES_TRADEOFF", "MITIGATED_BY"]),
            path("pat-a", ["pat-a", "cmp-c"], ["DEPENDS_ON"]),
            path(
                "pat-a",
                ["pat-a", "trd-t", "pat-b", "pat-far"],
                ["CAUSES_TRADEOFF", "MITIGATED_BY", "ALTERNATIVE_TO"],
            ),
        ],
        parent_edges=list(parents),
    )


def roles(ranked) -> dict[str, str]:
    return {n.id: n.role for n in ranked.subgraph.nodes}


def scores(ranked) -> dict[str, float]:
    return {n.id: n.score for n in ranked.subgraph.nodes}


def test_scores_follow_the_decay_and_edge_weight_formula(blank_settings):
    blank_settings.min_path_score = 0.0
    r = rank([hit("pat-a", 1.0)], [hit("pat-a", 1.0)], expansion(), NODES, blank_settings)
    s = scores(r)
    assert s["pat-a"] == 1.0
    assert s["trd-t"] == pytest.approx(0.7 * 1.0)
    assert s["cmp-c"] == pytest.approx(0.7 * 0.9)
    assert s["pat-b"] == pytest.approx(0.7 * 0.7 * 1.0 * 1.0)
    assert s["pat-far"] == pytest.approx(0.7**3 * 1.0 * 1.0 * 0.5)


def test_anchor_score_scales_the_whole_walk(blank_settings):
    r = rank([hit("pat-a", 0.5)], [hit("pat-a", 0.5)], expansion(), NODES, blank_settings)
    assert scores(r)["trd-t"] == pytest.approx(0.5 * 0.7)


def test_a_node_takes_its_best_path(blank_settings):
    # pat-b is reachable directly from a stronger anchor and through pat-a.
    ex = Expansion(
        paths=[
            path("pat-a", ["pat-a", "trd-t", "pat-b"], ["CAUSES_TRADEOFF", "MITIGATED_BY"]),
            path("pat-b", ["pat-b", "trd-t"], ["MITIGATED_BY"]),
        ],
        parent_edges=[],
    )
    r = rank([hit("pat-a", 1.0), hit("pat-b", 1.0)], [], ex, NODES, blank_settings)
    assert scores(r)["trd-t"] == pytest.approx(0.7)


def test_roles_anchor_primary_neighbor(blank_settings):
    blank_settings.min_path_score = 0.0
    r = rank([hit("pat-a", 1.0)], [hit("pat-a", 1.0)], expansion(), NODES, blank_settings)
    got = roles(r)
    assert got["pat-a"] == "anchor"
    assert got["trd-t"] == got["cmp-c"] == got["pat-b"] == got["pat-far"] == "primary"


def test_primary_set_is_capped_and_stays_connected(blank_settings):
    blank_settings.max_primary_nodes = 3
    r = rank([hit("pat-a", 1.0)], [], expansion(), NODES, blank_settings)
    got = roles(r)
    primary = {n for n, role in got.items() if role in ("anchor", "primary")}
    assert primary == {"pat-a", "trd-t", "cmp-c"}  # the three best scores
    # pat-b is cut from the primary set but is still a direct neighbour of trd-t
    assert got["pat-b"] == "neighbor"
    assert "pat-far" not in got  # 3 hops away: not a direct neighbour of a primary node


def test_a_deep_node_is_only_added_with_its_path(blank_settings):
    # Only pat-far would fit by score, but its path needs pat-a, trd-t, pat-b first.
    blank_settings.max_primary_nodes = 3
    ex = Expansion(
        paths=[path("pat-a", ["pat-a", "trd-t", "pat-b", "pat-far"],
                    ["CAUSES_TRADEOFF", "MITIGATED_BY", "ALTERNATIVE_TO"])],
        parent_edges=[],
    )
    r = rank([hit("pat-a", 1.0)], [], ex, NODES, blank_settings)
    ids = {n.id for n in r.subgraph.nodes}
    for e in r.subgraph.edges:
        assert e.source in ids and e.target in ids
    assert "pat-far" not in {n for n, role in roles(r).items() if role in ("anchor", "primary")}


def test_text_matches_outside_the_walk_are_kept_as_match(blank_settings):
    r = rank(
        [hit("pat-a", 1.0)],
        [hit("pat-a", 1.0), hit("pat-m", 0.8)],
        expansion(),
        NODES,
        blank_settings,
    )
    assert roles(r)["pat-m"] == "match"
    assert scores(r)["pat-m"] == 0.8
    assert not any("pat-m" in (e.source, e.target) for e in r.subgraph.edges)


def test_a_match_the_walk_reaches_keeps_its_graph_role(blank_settings):
    r = rank([hit("pat-a", 1.0)], [hit("trd-t", 0.6)], expansion(), NODES, blank_settings)
    assert roles(r)["trd-t"] == "primary"


def test_parents_appear_as_context_with_part_of_edges(blank_settings):
    parents = [edge("pat-a", "PART_OF", "dom-d"), edge("trd-t", "PART_OF", "dom-d")]
    r = rank([hit("pat-a", 1.0)], [], expansion(parents), NODES, blank_settings)
    assert roles(r)["dom-d"] == "context"
    part_of = [e for e in r.subgraph.edges if e.type.value == "PART_OF"]
    assert {(e.source, e.target) for e in part_of} == {("pat-a", "dom-d"), ("trd-t", "dom-d")}


def test_parent_chains_are_added_nearest_first(blank_settings):
    blank_settings.min_path_score = 0.0
    nodes = {**NODES, **{n.id: n for n in [node("mid", 2)]}}
    # pat-a -> pat-mid -> dom-d  (pat-mid has the same level here only for the test)
    parents = [edge("pat-a", "PART_OF", "pat-mid"), edge("pat-mid", "PART_OF", "dom-d")]
    blank_settings.max_subgraph_nodes = 7  # 5 primary + 2 context
    r = rank([hit("pat-a", 1.0)], [], expansion(parents), nodes, blank_settings)
    assert roles(r)["pat-mid"] == "context"
    assert roles(r)["dom-d"] == "context"
    blank_settings.max_subgraph_nodes = 6  # only room for one: the nearer one
    r = rank([hit("pat-a", 1.0)], [], expansion(parents), nodes, blank_settings)
    assert "pat-mid" in roles(r) and "dom-d" not in roles(r)


def test_total_node_cap_holds(blank_settings):
    blank_settings.max_subgraph_nodes = 5
    matches = [hit("pat-a", 1.0), hit("pat-m", 0.9), hit("pat-other", 0.8)]
    parents = [edge("pat-a", "PART_OF", "dom-d")]
    r = rank([hit("pat-a", 1.0)], matches, expansion(parents), NODES, blank_settings)
    assert len(r.subgraph.nodes) <= 5


def test_every_edge_has_both_endpoints_in_the_subgraph(blank_settings):
    blank_settings.max_subgraph_nodes = 4
    r = rank([hit("pat-a", 1.0)], [], expansion(), NODES, blank_settings)
    ids = {n.id for n in r.subgraph.nodes}
    assert r.subgraph.edges
    assert all(e.source in ids and e.target in ids for e in r.subgraph.edges)


def test_neighbor_cards_name_the_primary_node_they_connect_to(blank_settings):
    blank_settings.max_primary_nodes = 3
    r = rank([hit("pat-a", 1.0)], [], expansion(), NODES, blank_settings)
    [card] = r.neighbors
    assert card.node_id == "pat-b"
    assert card.connected_to == "trd-t"
    assert card.relation.value == "MITIGATED_BY"
    assert card.summary == "about b"
    assert card.title == "B"


def test_no_expansion_returns_anchors_and_matches_only(blank_settings):
    r = rank(
        [hit("pat-a", 1.0)],
        [hit("pat-a", 1.0), hit("pat-m", 0.7)],
        Expansion(paths=[], parent_edges=[]),
        NODES,
        blank_settings,
    )
    assert roles(r) == {"pat-a": "anchor", "pat-m": "match"}
    assert r.subgraph.edges == [] and r.neighbors == []


def test_nodes_are_ordered_by_role_then_score(blank_settings):
    r = rank([hit("pat-a", 1.0)], [hit("pat-m", 0.9)], expansion(), NODES, blank_settings)
    order = [n.role for n in r.subgraph.nodes]
    assert order == sorted(order, key=["anchor", "primary", "match", "neighbor", "context"].index)


def test_unknown_anchor_ids_are_ignored(blank_settings):
    r = rank([hit("pat-ghost", 1.0)], [], Expansion([], []), NODES, blank_settings)
    assert r.subgraph.nodes == []


def test_neighbors_are_not_crowded_out_by_context(blank_settings):
    blank_settings.max_primary_nodes = 3
    blank_settings.max_subgraph_nodes = 6  # 3 primary + 3 free
    parents = [edge(n, "PART_OF", "dom-d") for n in ("pat-a", "trd-t", "cmp-c", "pat-b")]
    r = rank([hit("pat-a", 1.0)], [], expansion(parents), NODES, blank_settings)
    got = roles(r)
    assert got["pat-b"] == "neighbor"
    assert got["dom-d"] == "context"
    assert len(got) == 5


def test_config_rejects_scores_that_could_exceed_one(blank_settings):
    from app.config import Settings

    with pytest.raises(ValueError):
        Settings(_env_file=None, edge_weights={"DEPENDS_ON": 1.5})
    with pytest.raises(ValueError):
        Settings(_env_file=None, hop_decay=1.2)


# --- precision rules ----------------------------------------------------------------


def test_weak_paths_are_dropped_instead_of_filling_the_cap(blank_settings):
    # pat-far scores 0.7^3 * 0.5 = 0.17, below the 0.25 floor, so it is not shown at all.
    r = rank([hit("pat-a", 1.0)], [], expansion(), NODES, blank_settings)
    assert "pat-far" not in roles(r)
    assert roles(r)["pat-b"] == "primary"


def test_a_backwards_causal_hop_after_the_first_is_penalized(blank_settings):
    # pat-a -> trd-t is forward. From trd-t, going back along CAUSES_TRADEOFF to pat-x
    # (another pattern that causes it) is a reverse hop and loses half its score.
    nodes = {**NODES, "pat-x": node("x")}
    ex = Expansion(
        paths=[GraphPath("pat-a", ("pat-a", "trd-t", "pat-x"),
                         (edge("pat-a", "CAUSES_TRADEOFF", "trd-t"), edge("pat-x", "CAUSES_TRADEOFF", "trd-t")))],
        parent_edges=[],
    )
    blank_settings.min_path_score = 0.0
    s = scores(rank([hit("pat-a", 1.0)], [], ex, nodes, blank_settings))
    assert s["pat-x"] == pytest.approx(0.7 * 0.7 * 0.5)


def test_a_first_hop_against_the_edge_direction_keeps_full_weight(blank_settings):
    # Anchored on the trade-off itself, the patterns that cause it are directly relevant.
    ex = Expansion(
        paths=[GraphPath("trd-t", ("trd-t", "pat-a"), (edge("pat-a", "CAUSES_TRADEOFF", "trd-t"),))],
        parent_edges=[],
    )
    assert scores(rank([hit("trd-t", 1.0)], [], ex, NODES, blank_settings))["pat-a"] == pytest.approx(0.7)


def test_passing_through_a_hub_is_penalized(blank_settings):
    ex = Expansion(
        paths=[path("pat-a", ["pat-a", "pat-b", "cmp-c"], ["DEPENDS_ON", "DEPENDS_ON"])],
        parent_edges=[],
    )
    blank_settings.min_path_score = 0.0
    plain = scores(rank([hit("pat-a", 1.0)], [], ex, NODES, blank_settings))["cmp-c"]
    hub = scores(rank([hit("pat-a", 1.0)], [], ex, NODES, blank_settings, degree={"pat-b": 8}))["cmp-c"]
    assert hub == pytest.approx(plain * blank_settings.hub_factor, abs=1e-3)


def test_chains_are_the_longest_best_paths_in_walk_order(blank_settings):
    r = rank([hit("pat-a", 1.0)], [], expansion(), NODES, blank_settings)
    ids = [c.node_ids for c in r.chains]
    assert ("pat-a", "trd-t", "pat-b") in ids
    assert ("pat-a", "cmp-c") in ids
    assert ("pat-a", "trd-t") not in ids  # a prefix of a longer chain


# --- supplement_insights --------------------------------------------------------------------

from collections import defaultdict

from app.models import NeighborInsight, Subgraph, SubgraphNode
from app.retrieval.rank import supplement_insights

WEIGHTS = {"CAUSES_TRADEOFF": 1.0, "MITIGATED_BY": 1.0, "DEPENDS_ON": 0.9, "ALTERNATIVE_TO": 0.5}


def sg(*pairs) -> Subgraph:
    return Subgraph(
        nodes=[SubgraphNode(**NODES[i].model_dump(), role=r, score=0.5) for i, r in pairs], edges=[]
    )


def index(*edges):
    out, inc = defaultdict(list), defaultdict(list)
    for e in edges:
        out[e.source].append(e)
        inc[e.target].append(e)
    return out, inc


def test_supplement_adds_direct_neighbors_outside_the_subgraph():
    out, inc = index(edge("pat-a", "ALTERNATIVE_TO", "pat-other"), edge("pat-a", "DEPENDS_ON", "cmp-c"))
    cards = supplement_insights([], sg(("pat-a", "anchor")), out, inc, NODES, WEIGHTS)
    assert [c.node_id for c in cards] == ["cmp-c", "pat-other"]  # stronger relationship first
    assert all(c.connected_to == "pat-a" for c in cards)


def test_supplement_skips_structure_nodes_already_shown_and_existing_cards():
    out, inc = index(
        edge("pat-a", "PART_OF", "dom-d"),  # structural, not an insight
        edge("pat-a", "DEPENDS_ON", "cmp-c"),  # already in the subgraph
        edge("pat-a", "ALTERNATIVE_TO", "pat-other"),  # already a card
        edge("pat-a", "MITIGATED_BY", "pat-m"),
    )
    have = NeighborInsight(node_id="pat-other", title="Other", relation="ALTERNATIVE_TO", connected_to="pat-a", summary="s")
    cards = supplement_insights([have], sg(("pat-a", "anchor"), ("cmp-c", "primary")), out, inc, NODES, WEIGHTS)
    assert [c.node_id for c in cards] == ["pat-other", "pat-m"]


def test_supplement_leaves_enough_cards_alone_and_never_exceeds_the_minimum():
    out, inc = index(*[edge("pat-a", "DEPENDS_ON", f"pat-{s}") for s in ("m", "other", "far", "b")])
    three = [NeighborInsight(node_id=f"pat-{s}", title=s, relation="DEPENDS_ON", connected_to="pat-a", summary="s") for s in "xyz"]
    assert supplement_insights(three, sg(("pat-a", "anchor")), out, inc, NODES, WEIGHTS) == three
    assert len(supplement_insights([], sg(("pat-a", "anchor")), out, inc, NODES, WEIGHTS)) == 3


def test_supplement_falls_back_to_same_domain_siblings_when_edges_run_out():
    # pat-a has no meaningful edge left, but shares a parent domain with pat-b and pat-m.
    out, inc = index(
        edge("pat-a", "PART_OF", "dom-d"), edge("pat-b", "PART_OF", "dom-d"),
        edge("pat-m", "PART_OF", "dom-d"), edge("cmp-c", "PART_OF", "dom-d"),
    )
    cards = supplement_insights([], sg(("pat-a", "anchor"), ("dom-d", "context")), out, inc, NODES, WEIGHTS)
    assert [c.node_id for c in cards] == ["pat-b", "pat-m"]  # same level only: not the component
    assert all(c.relation.value == "PART_OF" and c.connected_to == "dom-d" for c in cards)


def test_a_real_edge_beats_a_sibling():
    out, inc = index(
        edge("pat-a", "PART_OF", "dom-d"), edge("pat-b", "PART_OF", "dom-d"),
        edge("pat-a", "ALTERNATIVE_TO", "pat-other"),
    )
    cards = supplement_insights([], sg(("pat-a", "anchor"), ("dom-d", "context")), out, inc, NODES, WEIGHTS)
    assert [c.node_id for c in cards] == ["pat-other", "pat-b"]
