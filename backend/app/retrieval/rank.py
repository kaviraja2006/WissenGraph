"""Score the expanded graph, trim it to the node cap and label each node's role.

    score(node) = max over paths of  anchor_score x decay^hops x product(edge weights)

Non-anchor scores are derived relevance scores, not probabilities.
"""

from dataclasses import dataclass

from app.config import Settings
from app.models import Edge, NeighborInsight, Node, Subgraph, SubgraphNode
from app.retrieval.anchors import FusedHit
from app.retrieval.expand import Expansion

DEFAULT_EDGE_WEIGHT = 0.5
CONTEXT_RESERVE = 2

_ROLE_ORDER = {"anchor": 0, "primary": 1, "match": 2, "neighbor": 3, "context": 4}


@dataclass(frozen=True)
class Ranked:
    subgraph: Subgraph
    neighbors: list[NeighborInsight]


@dataclass(frozen=True)
class _Best:
    score: float
    nodes: tuple[str, ...]  # best path from an anchor, ending at this node


def rank(
    anchors: list[FusedHit],
    matches: list[FusedHit],
    expansion: Expansion,
    nodes: dict[str, Node],
    settings: Settings,
) -> Ranked:
    anchor_score = {a.node_id: a.score for a in anchors if a.node_id in nodes}
    best = _score_paths(anchor_score, expansion, settings)

    primary = _pick_primary(anchor_score, best, settings.max_primary_nodes)
    kept: dict[str, tuple[str, float]] = {
        n: ("anchor" if n in anchor_score else "primary", best[n].score) for n in primary
    }
    cap = settings.max_subgraph_nodes

    # Strong text matches the walk did not reach. They may appear unconnected.
    for m in matches:
        if len(kept) >= cap:
            break
        if m.node_id in nodes and m.node_id not in kept:
            kept[m.node_id] = ("match", m.score)

    # Neighbor cards are the more useful extra, but parent domains give structure. Context
    # may not crowd neighbors out entirely, so neighbors go first up to a reserve of
    # CONTEXT_RESERVE slots, then context, then any neighbors that are left.
    path_edges = list({_key(e): e for p in expansion.paths for e in p.edges}.values())
    _add_neighbors(kept, primary, path_edges, best, cap - CONTEXT_RESERVE)
    _add_context(kept, expansion.parent_edges, nodes, cap)
    _add_neighbors(kept, primary, path_edges, best, cap)

    edges = [
        e
        for e in [*path_edges, *expansion.parent_edges]
        if e.source in kept and e.target in kept
    ]
    edges = list({_key(e): e for e in edges}.values())

    ordered = sorted(kept.items(), key=lambda kv: (_ROLE_ORDER[kv[1][0]], -kv[1][1], kv[0]))
    subgraph = Subgraph(
        nodes=[
            SubgraphNode(**nodes[node_id].model_dump(), role=role, score=round(score, 4))
            for node_id, (role, score) in ordered
        ],
        edges=edges,
    )
    return Ranked(subgraph=subgraph, neighbors=_insights(kept, primary, edges, nodes))


def _score_paths(
    anchor_score: dict[str, float], expansion: Expansion, settings: Settings
) -> dict[str, _Best]:
    best = {a: _Best(s, (a,)) for a, s in anchor_score.items()}
    for path in expansion.paths:
        score = anchor_score.get(path.anchor_id)
        if score is None:
            continue
        for hop, edge in enumerate(path.edges, start=1):
            weight = settings.edge_weights.get(edge.type.value, DEFAULT_EDGE_WEIGHT)
            score *= settings.hop_decay * weight
            node_id = path.node_ids[hop]
            current = best.get(node_id)
            if current is None or score > current.score:
                best[node_id] = _Best(score, path.node_ids[: hop + 1])
    return best


def _pick_primary(
    anchor_score: dict[str, float], best: dict[str, _Best], limit: int
) -> list[str]:
    """Anchors first, then the best-scoring path nodes. A node is only added together
    with the path that reaches it, so the primary set stays connected."""
    chosen: list[str] = sorted(anchor_score, key=lambda a: (-anchor_score[a], a))[:limit]
    candidates = sorted(
        (n for n in best if n not in anchor_score), key=lambda n: (-best[n].score, n)
    )
    for node_id in candidates:
        missing = [n for n in best[node_id].nodes if n not in chosen]
        if len(chosen) + len(missing) > limit:
            continue
        chosen.extend(missing)
    return chosen


def _add_context(
    kept: dict[str, tuple[str, float]], parent_edges: list[Edge], nodes: dict[str, Node], cap: int
) -> None:
    """Add PART_OF ancestors nearest first, so a chain is never cut in the middle."""
    parents: dict[str, list[str]] = {}
    for e in parent_edges:
        if e.target in nodes:
            parents.setdefault(e.source, []).append(e.target)
    frontier = list(kept)
    while frontier and len(kept) < cap:
        next_frontier: list[str] = []
        for child in frontier:
            for parent in sorted(parents.get(child, [])):
                if len(kept) >= cap:
                    return
                if parent not in kept:
                    kept[parent] = ("context", 0.0)
                    next_frontier.append(parent)
        frontier = next_frontier


def _add_neighbors(
    kept: dict[str, tuple[str, float]],
    primary: list[str],
    path_edges: list[Edge],
    best: dict[str, _Best],
    cap: int,
) -> None:
    """Direct neighbors of primary nodes that are not already in the subgraph."""
    primary_set = set(primary)
    found: dict[str, float] = {}
    for e in path_edges:
        for inside, outside in ((e.source, e.target), (e.target, e.source)):
            if inside in primary_set and outside not in kept and outside in best:
                found[outside] = best[outside].score
    for node_id in sorted(found, key=lambda n: (-found[n], n)):
        if len(kept) >= cap:
            return
        kept[node_id] = ("neighbor", found[node_id])


def _insights(
    kept: dict[str, tuple[str, float]],
    primary: list[str],
    edges: list[Edge],
    nodes: dict[str, Node],
) -> list[NeighborInsight]:
    """One card per neighbor, naming the primary concept it connects to."""
    rank_of = {n: i for i, n in enumerate(primary)}
    cards: list[NeighborInsight] = []
    for node_id, (role, _) in kept.items():
        if role != "neighbor":
            continue
        links = [
            (rank_of[other], e)
            for e in edges
            for this, other in ((e.source, e.target), (e.target, e.source))
            if this == node_id and other in rank_of
        ]
        if not links:
            continue
        _, edge = min(links, key=lambda pair: pair[0])
        connected = edge.source if edge.target == node_id else edge.target
        cards.append(
            NeighborInsight(
                node_id=node_id,
                title=nodes[node_id].title,
                relation=edge.type,
                connected_to=connected,
                summary=nodes[node_id].summary,
            )
        )
    scores = {n: s for n, (_, s) in kept.items()}
    return sorted(cards, key=lambda c: (-scores[c.node_id], c.node_id))


def _key(e: Edge) -> tuple[str, str, str]:
    return (e.source, e.type.value, e.target)
