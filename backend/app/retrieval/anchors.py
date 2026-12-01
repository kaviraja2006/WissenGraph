"""Rank fusion of vector and keyword results, and anchor selection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FusedHit:
    node_id: str
    score: float  # fused score divided by the top fused score, so the best hit is 1.0
    vector_similarity: float | None = None
    vector_rank: int | None = None  # 1-based
    keyword_rank: int | None = None  # 1-based


def reciprocal_rank_fusion(
    vector_hits: list[tuple[str, float]], keyword_ids: list[str], k: int = 60
) -> list[FusedHit]:
    """score = sum of 1 / (k + rank) over the lists a node appears in, best first.

    Ties are broken by node id so the order is stable between runs.
    """
    raw: dict[str, float] = {}
    similarity: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    keyword_rank: dict[str, int] = {}

    for rank, (node_id, sim) in enumerate(vector_hits, start=1):
        raw[node_id] = raw.get(node_id, 0.0) + 1.0 / (k + rank)
        similarity[node_id] = sim
        vector_rank[node_id] = rank
    for rank, node_id in enumerate(keyword_ids, start=1):
        raw[node_id] = raw.get(node_id, 0.0) + 1.0 / (k + rank)
        keyword_rank[node_id] = rank

    if not raw:
        return []
    top = max(raw.values())
    ordered = sorted(raw, key=lambda n: (-raw[n], n))
    return [
        FusedHit(
            node_id=n,
            score=raw[n] / top,
            vector_similarity=similarity.get(n),
            vector_rank=vector_rank.get(n),
            keyword_rank=keyword_rank.get(n),
        )
        for n in ordered
    ]


def select_anchors(
    fused: list[FusedHit],
    title_ids: list[str] | None = None,
    anchor_count: int = 3,
    text_match_count: int = 5,
) -> tuple[list[FusedHit], list[FusedHit]]:
    """Returns (anchors, text matches), both in fused order.

    Anchors start the graph walk. Nodes the message names exactly (title or alias) take
    up to anchor_count - 1 anchor places, so a named concept such as "Kafka" is not
    crowded out by semantically close ones; the rest go to the best fused hits.
    Text matches are always kept in the prompt and subgraph, even if the walk does not
    reach them: the top few fused hits plus every exact name match.
    """
    by_id = {h.node_id: h for h in fused}
    named = [i for i in (title_ids or []) if i in by_id]

    chosen = set(named[: max(1, anchor_count - 1)])
    for hit in fused:
        if len(chosen) >= anchor_count:
            break
        chosen.add(hit.node_id)

    anchors = [h for h in fused if h.node_id in chosen]
    keep = {h.node_id for h in fused[:text_match_count]} | set(named) | chosen
    return anchors, [h for h in fused if h.node_id in keep]
