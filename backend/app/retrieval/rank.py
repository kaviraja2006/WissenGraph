"""Score the expanded graph, trim it to the node cap and label each node's role.

    score(node) = max over paths of  anchor_score x decay^hops x product(edge weights)
                  x reverse_hop_factor per causal edge walked backwards after the first hop
                  x hub_factor per intermediate hub the path passes through

Non-anchor scores are derived relevance scores, not probabilities.
"""

from dataclasses import dataclass

from app.config import Settings
from app.models import Edge, EdgeType, NeighborInsight, Node, Subgraph, SubgraphNode
from app.retrieval.anchors import FusedHit
from app.retrieval.expand import Expansion

DEFAULT_EDGE_WEIGHT = 0.5
CONTEXT_RESERVE = 2

_ROLE_ORDER = {"anchor": 0, "primary": 1, "match": 2, "neighbor": 3, "context": 4}


@dataclass(frozen=True)
class Ranked:
    subgraph: Subgraph
    neighbors: list[NeighborInsight]
    chains: list["Chain"]  # best multi-hop paths, strongest first, for the prompt


@dataclass(frozen=True)
class Chain:
    node_ids: tuple[str, ...]
    edges: tuple[Edge, ...]  # edges[i] joins node_ids[i] and node_ids[i + 1] in either direction


@dataclass(frozen=True)
class _Best:
    score: float
    nodes: tuple[str, ...]  # best path from an anchor, ending at this node
    edges: tuple[Edge, ...] = ()

MAX_CHAINS = 4
_DIRECTED = ("CAUSES_TRADEOFF", "MITIGATED_BY", "DEPENDS_ON")


def rank(
    anchors: list[FusedHit],
    matches: list[FusedHit],
    expansion: Expansion,
    nodes: dict[str, Node],
    settings: Settings,
    degree: dict[str, int] | None = None,
) -> Ranked:
    anchor_score = {a.node_id: a.score for a in anchors if a.node_id in nodes}
    best = _score_paths(anchor_score, expansion, settings, degree or {})

    primary = _pick_primary(anchor_score, best, settings.max_primary_nodes, settings.min_path_score)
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
    _add_neighbors(kept, primary, path_edges, best, cap - CONTEXT_RESERVE, settings.min_path_score)
    _add_context(kept, expansion.parent_edges, nodes, cap)
    _add_neighbors(kept, primary, path_edges, best, cap, settings.min_path_score)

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
    return Ranked(
        subgraph=subgraph,
        neighbors=_insights(kept, primary, edges, nodes),
        chains=_chains(primary, anchor_score, best),
    )


def _score_paths(
    anchor_score: dict[str, float],
    expansion: Expansion,
    settings: Settings,
    degree: dict[str, int],
) -> dict[str, _Best]:
    best = {a: _Best(s, (a,)) for a, s in anchor_score.items()}
    for path in expansion.paths:
        score = anchor_score.get(path.anchor_id)
        if score is None:
            continue
        for hop, edge in enumerate(path.edges, start=1):
            weight = settings.edge_weights.get(edge.type.value, DEFAULT_EDGE_WEIGHT)
            score *= settings.hop_decay * weight
            came_from = path.node_ids[hop - 1]
            # Backwards along a causal edge after the first hop is how a path leaves the
            # question's topic: trade-off -> some other pattern that also causes it.
            if hop >= 2 and edge.type.value in _DIRECTED and edge.source != came_from:
                score *= settings.reverse_hop_factor
            # Passing through a hub (not starting from one) pulls in unrelated branches.
            if hop >= 2 and degree.get(came_from, 0) >= settings.hub_degree:
                score *= settings.hub_factor
            node_id = path.node_ids[hop]
            current = best.get(node_id)
            if current is None or score > current.score:
                best[node_id] = _Best(score, path.node_ids[: hop + 1], path.edges[:hop])
    return best


def _pick_primary(
    anchor_score: dict[str, float], best: dict[str, _Best], limit: int, min_score: float = 0.0
) -> list[str]:
    """Anchors first, then the best-scoring path nodes. A node is only added together
    with the path that reaches it, so the primary set stays connected."""
    chosen: list[str] = sorted(anchor_score, key=lambda a: (-anchor_score[a], a))[:limit]
    candidates = sorted(
        (n for n in best if n not in anchor_score and best[n].score >= min_score),
        key=lambda n: (-best[n].score, n),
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
    min_score: float = 0.0,
) -> None:
    """Direct neighbors of primary nodes that are not already in the subgraph. Weak ones
    are left out rather than used to fill the cap."""
    primary_set = set(primary)
    found: dict[str, float] = {}
    for e in path_edges:
        for inside, outside in ((e.source, e.target), (e.target, e.source)):
            if (
                inside in primary_set
                and outside not in kept
                and outside in best
                and best[outside].score >= min_score
            ):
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


MIN_INSIGHTS = 3


def supplement_insights(
    existing: list[NeighborInsight],
    subgraph: Subgraph,
    outgoing: dict[str, list[Edge]],
    incoming: dict[str, list[Edge]],
    nodes: dict[str, Node],
    edge_weights: dict[str, float],
    minimum: int = MIN_INSIGHTS,
) -> list[NeighborInsight]:
    """Top up the related-insight cards when the graph walk left fewer than `minimum`.

    The walk only offers nodes it reached and that are not already in the subgraph, so a question
    whose reach is fully used up gets no cards at all. These extras are direct neighbors of the
    retrieved concepts, read from the knowledge base: meaningful edges only (not the structural
    PART_OF), edges from the concepts the question is about first, then same-domain siblings, then edges from looser text matches. They are
    cards only: the subgraph the answer and the benchmark use is unchanged."""
    if len(existing) >= minimum:
        return existing
    # Preference order: (0) a meaningful edge from an anchor or walked node, (1) a sibling concept
    # of the same kind in the same domain, (2) a meaningful edge from a looser text match.
    role = {n.id: n.role for n in subgraph.nodes}
    retrieved = [i for i, r in role.items() if r in ("anchor", "primary", "match")]
    core = [i for i in retrieved if role[i] != "match"]
    in_graph = set(role)
    taken = {c.node_id for c in existing}
    best: dict[str, tuple[tuple[int, float, int], str, EdgeType]] = {}

    def offer(other: str, key: tuple[int, float, int], connected_to: str, relation: EdgeType) -> None:
        if other in in_graph or other in taken or other not in nodes:
            return
        if other not in best or key < best[other][0]:
            best[other] = (key, connected_to, relation)

    for rank_pos, source in enumerate(retrieved):
        tier = 0 if role[source] != "match" else 2
        for edge in [*outgoing.get(source, []), *incoming.get(source, [])]:
            if edge.type.value == "PART_OF":
                continue
            other = edge.target if edge.source == source else edge.source
            offer(other, (tier, -edge_weights.get(edge.type.value, DEFAULT_EDGE_WEIGHT), rank_pos), source, edge.type)
    for rank_pos, source in enumerate(core):
        for up in outgoing.get(source, []):
            if up.type.value != "PART_OF":
                continue
            for down in incoming.get(up.target, []):
                if down.type.value == "PART_OF" and down.source != source and nodes.get(down.source) and nodes[down.source].level == nodes[source].level:
                    offer(down.source, (1, 0.0, rank_pos), up.target, EdgeType.PART_OF)
    order = sorted(best, key=lambda n: (best[n][0], n))
    extra = [
        NeighborInsight(
            node_id=n, title=nodes[n].title, relation=best[n][2],
            connected_to=best[n][1], summary=nodes[n].summary,
        )
        for n in order[: minimum - len(existing)]
    ]
    return [*existing, *extra]


def _chains(
    primary: list[str], anchor_score: dict[str, float], best: dict[str, _Best]
) -> list[Chain]:
    """The best path to each non-anchor primary node, longest first when one extends another,
    strongest first overall. These are the reasoning chains the answer should follow."""
    paths = {
        best[n].nodes: best[n]
        for n in primary
        if n not in anchor_score and n in best and best[n].edges and set(best[n].nodes) <= set(primary)
    }
    maximal = [
        b for nodes, b in paths.items()
        if not any(o != nodes and o[: len(nodes)] == nodes for o in paths)
    ]
    maximal.sort(key=lambda b: (-b.score, b.nodes))
    return [Chain(b.nodes, b.edges) for b in maximal[:MAX_CHAINS]]


def _key(e: Edge) -> tuple[str, str, str]:
    return (e.source, e.type.value, e.target)
