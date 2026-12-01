"""Graph expansion from the anchors. Fixed, parameterized Cypher; the LLM never writes it."""

import logging
from dataclasses import dataclass

from neo4j.exceptions import ServiceUnavailable, SessionExpired

from app.db.neo4j_client import Neo4jClient
from app.models import Edge

logger = logging.getLogger(__name__)

ALLOWED_HOPS = (2, 3)
# Per anchor. rank() keeps at most 12 nodes, so a few dozen shortest paths are plenty.
DEFAULT_PATH_LIMIT = 50

# Meaning-carrying edges, followed in both directions. Paths never revisit a node, so a walk
# cannot bounce A -> B -> A -> C through a shared neighbor. PART_OF is not walked here:
# going down from a domain would pull in its whole branch.
_PATHS_TEMPLATE = """
UNWIND $anchor_ids AS anchor_id
CALL (anchor_id) {{
  MATCH p = (a:Concept {{id: anchor_id}})
        -[:DEPENDS_ON|CAUSES_TRADEOFF|MITIGATED_BY|ALTERNATIVE_TO*1..{hops}]-
        (n:Concept)
  WHERE all(x IN nodes(p) WHERE single(y IN nodes(p) WHERE y = x))
  RETURN p
  ORDER BY length(p)
  LIMIT $limit
}}
RETURN anchor_id,
       [x IN nodes(p) | x.id] AS node_ids,
       [r IN relationships(p) |
          {{source: startNode(r).id, target: endNode(r).id,
           type: type(r), note: r.note}}] AS edges
"""

# PART_OF is followed upward only, and each edge is returned once.
_PARENTS = """
MATCH (n:Concept)-[:PART_OF*0..2]->(x:Concept)-[r:PART_OF]->(parent:Concept)
WHERE n.id IN $ids
RETURN DISTINCT startNode(r).id AS source, endNode(r).id AS target,
       type(r) AS type, r.note AS note
"""


@dataclass(frozen=True)
class GraphPath:
    anchor_id: str
    node_ids: tuple[str, ...]  # starts at the anchor
    edges: tuple[Edge, ...]  # edges[i] joins node_ids[i] and node_ids[i + 1]


@dataclass(frozen=True)
class Expansion:
    paths: list[GraphPath]
    parent_edges: list[Edge]  # PART_OF edges, child -> parent


def paths_query(max_hops: int) -> str:
    """Cypher cannot take the hop count as a parameter, so only 2 or 3 is inserted."""
    if max_hops not in ALLOWED_HOPS:
        raise ValueError(f"max_hops must be one of {ALLOWED_HOPS}, got {max_hops!r}")
    return _PATHS_TEMPLATE.format(hops=max_hops)


async def expand(
    neo4j: Neo4jClient,
    anchor_ids: list[str],
    max_hops: int,
    path_limit: int = DEFAULT_PATH_LIMIT,
) -> Expansion:
    """Walk from every anchor in one query, then fetch the parents of every node reached.

    A connection the server has dropped surfaces as SessionExpired or ServiceUnavailable. The
    walk only reads, so it is retried once, on a fresh connection from the pool.
    """
    try:
        return await _expand_once(neo4j, anchor_ids, max_hops, path_limit)
    except (SessionExpired, ServiceUnavailable):
        logger.warning("Graph connection dropped; retrying once")
        return await _expand_once(neo4j, anchor_ids, max_hops, path_limit)


async def _expand_once(
    neo4j: Neo4jClient, anchor_ids: list[str], max_hops: int, path_limit: int
) -> Expansion:
    query = paths_query(max_hops)
    if not anchor_ids:
        return Expansion(paths=[], parent_edges=[])

    edges: dict[tuple[str, str, str, str | None], Edge] = {}  # validated once per edge

    def edge_of(raw: dict) -> Edge:
        key = (raw["source"], raw["type"], raw["target"], raw.get("note"))
        if key not in edges:
            edges[key] = Edge.model_validate(raw)
        return edges[key]

    async with neo4j.session() as session:
        result = await session.run(query, anchor_ids=anchor_ids, limit=path_limit)
        rows = [record.data() async for record in result]
        paths = [
            GraphPath(
                anchor_id=row["anchor_id"],
                node_ids=tuple(row["node_ids"]),
                edges=tuple(edge_of(e) for e in row["edges"]),
            )
            for row in rows
        ]

        reached = {*anchor_ids, *(n for p in paths for n in p.node_ids)}
        result = await session.run(_PARENTS, ids=sorted(reached))
        parent_rows = [record.data() async for record in result]

    parent_edges = [edge_of(r) for r in parent_rows]  # the query already returns each edge once
    return Expansion(paths=paths, parent_edges=parent_edges)
