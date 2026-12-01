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
    vector_hits: list[tuple[str, float]],
    keyword_ids: list[str],
    k: int = 60,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[FusedHit]:
    """score = sum of weight / (k + rank) over the lists a node appears in, best first.

    Keyword matches are noisier than vector matches, so callers may weight them lower.
    Ties are broken by node id so the order is stable between runs.
    """
    raw: dict[str, float] = {}
    similarity: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    keyword_rank: dict[str, int] = {}

    for rank, (node_id, sim) in enumerate(vector_hits, start=1):
        raw[node_id] = raw.get(node_id, 0.0) + vector_weight / (k + rank)
        similarity[node_id] = sim
        vector_rank[node_id] = rank
    for rank, node_id in enumerate(keyword_ids, start=1):
        raw[node_id] = raw.get(node_id, 0.0) + keyword_weight / (k + rank)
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


KEYWORD_ONLY_MAX_RANK = 3  # a hit with no vector similarity must be a top keyword result


def _is_strong(hit: FusedHit, min_similarity: float) -> bool:
    """Evidence that a hit is really about the question, not just a nearby word or topic."""
    if hit.vector_similarity is not None:
        return hit.vector_similarity >= min_similarity
    return hit.keyword_rank is not None and hit.keyword_rank <= KEYWORD_ONLY_MAX_RANK


def select_anchors(
    fused: list[FusedHit],
    title_ids: list[str] | None = None,
    anchor_count: int = 3,
    text_match_count: int = 5,
    levels: dict[str, int] | None = None,
    min_similarity: float = 0.0,
) -> tuple[list[FusedHit], list[FusedHit]]:
    """Returns (anchors, text matches), both in fused order.

    Anchors start the graph walk. Nodes the message names exactly (title or alias) take
    up to anchor_count - 1 anchor places, so a named concept such as "Kafka" is not
    crowded out by semantically close ones; the rest go to the best fused hits.
    Text matches are always kept in the prompt and subgraph, even if the walk does not
    reach them: the top few fused hits plus every exact name match.

    Precision rules for hits the message did not name:
    - Level 1 domains are context, not search seeds. They are only used when no level 2-4
      concept qualifies at all.
    - A hit must clear `min_similarity` (or be a top keyword result). The best qualifying
      hit is always kept, so a question that passed the relevance check still has an anchor.
    """
    by_id = {h.node_id: h for h in fused}
    named = [i for i in (title_ids or []) if i in by_id]
    named_set = set(named)

    def is_domain(hit: FusedHit) -> bool:
        return levels is not None and levels.get(hit.node_id) == 1

    pool = [h for h in fused if h.node_id not in named_set]
    specific = [h for h in pool if not is_domain(h)]
    candidates = specific or pool  # domains only as a last resort
    qualified = [h for h in candidates if _is_strong(h, min_similarity)]
    if not qualified and candidates and not named:
        qualified = candidates[:1]
    qualified_ids = {h.node_id for h in qualified}

    chosen = set(named[: max(1, anchor_count - 1)])
    for hit in qualified:
        if len(chosen) >= anchor_count:
            break
        chosen.add(hit.node_id)
    if not chosen and fused:  # nothing qualified and nothing named: keep the single best hit
        chosen.add(fused[0].node_id)

    anchors = [h for h in fused if h.node_id in chosen]
    keep = {h.node_id for h in fused[:text_match_count] if h.node_id in qualified_ids}
    keep |= named_set | chosen
    return anchors, [h for h in fused if h.node_id in keep]
