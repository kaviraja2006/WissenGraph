import pytest

from app.retrieval.anchors import FusedHit, reciprocal_rank_fusion, select_anchors


def test_rrf_rewards_appearing_in_both_lists():
    fused = reciprocal_rank_fusion(
        vector_hits=[("a", 0.9), ("b", 0.8), ("c", 0.7)], keyword_ids=["b", "d"], k=60
    )
    assert [h.node_id for h in fused] == ["b", "a", "d", "c"]
    assert fused[0].score == 1.0
    assert fused[0].vector_rank == 2 and fused[0].keyword_rank == 1
    assert fused[0].vector_similarity == 0.8


def test_rrf_scores_match_the_formula():
    fused = reciprocal_rank_fusion([("a", 0.9)], ["a", "b"], k=60)
    top = 1 / 61 + 1 / 61
    assert fused[0].score == 1.0
    assert fused[1].node_id == "b"
    assert fused[1].score == pytest.approx((1 / 62) / top)


def test_rrf_tie_break_is_by_id():
    fused = reciprocal_rank_fusion([("b", 0.5)], ["a"], k=60)
    assert [h.node_id for h in fused] == ["a", "b"]


def test_rrf_with_no_input():
    assert reciprocal_rank_fusion([], []) == []


def fused_list(n: int) -> list[FusedHit]:
    return reciprocal_rank_fusion([(f"n{i}", 0.9 - i / 100) for i in range(n)], [])


def test_top_hits_become_anchors_and_matches():
    anchors, matches = select_anchors(fused_list(8))
    assert [a.node_id for a in anchors] == ["n0", "n1", "n2"]
    assert [m.node_id for m in matches] == ["n0", "n1", "n2", "n3", "n4"]


def test_named_concepts_take_anchor_places_and_stay_in_matches():
    anchors, matches = select_anchors(fused_list(8), title_ids=["n6"])
    assert {a.node_id for a in anchors} == {"n0", "n1", "n6"}
    assert "n6" in {m.node_id for m in matches}


def test_named_concepts_cannot_take_every_anchor_place():
    anchors, _ = select_anchors(fused_list(8), title_ids=["n5", "n6", "n7"])
    assert {a.node_id for a in anchors} == {"n5", "n6", "n0"}


def test_names_missing_from_the_fused_list_are_ignored():
    anchors, matches = select_anchors(fused_list(4), title_ids=["unknown"])
    assert [a.node_id for a in anchors] == ["n0", "n1", "n2"]
    assert all(m.node_id != "unknown" for m in matches)


def test_fewer_hits_than_anchor_places():
    anchors, matches = select_anchors(fused_list(2))
    assert len(anchors) == 2 and len(matches) == 2


# --- precision rules ----------------------------------------------------------------


def hits(*items):
    """(id, similarity) pairs, best first, fused by vector rank alone."""
    return reciprocal_rank_fusion(list(items), [])


def test_weighted_fusion_lets_vector_outrank_keyword():
    even = reciprocal_rank_fusion([("a", 0.9)], ["b"], k=60)
    assert [h.node_id for h in even] == ["a", "b"]  # equal weights: tie broken by id
    weighted = reciprocal_rank_fusion([("b", 0.9)], ["a"], k=60, keyword_weight=0.7)
    assert [h.node_id for h in weighted] == ["b", "a"]


def test_domains_are_not_anchors_or_matches_when_a_specific_concept_qualifies():
    fused = hits(("pat-a", 0.8), ("dom-x", 0.78), ("pat-b", 0.7), ("cmp-c", 0.66))
    levels = {"pat-a": 2, "dom-x": 1, "pat-b": 2, "cmp-c": 3}
    anchors, matches = select_anchors(fused, levels=levels, min_similarity=0.6)
    assert [a.node_id for a in anchors] == ["pat-a", "pat-b", "cmp-c"]
    assert "dom-x" not in {m.node_id for m in matches}


def test_a_domain_is_used_when_nothing_else_is_left():
    fused = hits(("dom-x", 0.8))
    anchors, _ = select_anchors(fused, levels={"dom-x": 1}, min_similarity=0.6)
    assert [a.node_id for a in anchors] == ["dom-x"]


def test_weak_hits_below_the_floor_are_dropped_but_the_best_always_stays():
    fused = hits(("pat-a", 0.8), ("pat-b", 0.47), ("pat-c", 0.45))
    anchors, matches = select_anchors(fused, min_similarity=0.6)
    assert [a.node_id for a in anchors] == ["pat-a"]
    assert [m.node_id for m in matches] == ["pat-a"]
    weak = hits(("pat-a", 0.5), ("pat-b", 0.45))
    anchors, _ = select_anchors(weak, min_similarity=0.6)
    assert [a.node_id for a in anchors] == ["pat-a"]


def test_named_concepts_bypass_the_floor():
    fused = hits(("pat-a", 0.8), ("pat-b", 0.3))
    anchors, matches = select_anchors(fused, title_ids=["pat-b"], min_similarity=0.6)
    assert {a.node_id for a in anchors} == {"pat-a", "pat-b"}
    assert "pat-b" in {m.node_id for m in matches}
