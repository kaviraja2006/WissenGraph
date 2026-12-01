"""Load data/knowledge_base.json into Neo4j and ChromaDB.

    python backend/ingest.py             validate, then update both stores
    python backend/ingest.py --dry-run   validate only; no network calls
    python backend/ingest.py --reset     wipe both stores first (needed after
                                         changing the embedding model)

Safe to re-run: nodes and edges are merged by identity, the file is the source of
truth (anything no longer in it is removed), and only new or changed nodes are sent to
the embedding API. Embeddings are computed BEFORE anything is written, so an embedding
failure leaves both stores untouched.
"""

import argparse
import asyncio
import hashlib
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chromadb.api.models.Collection import Collection  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.chroma_client import ChromaStore, ChromaStoreError  # noqa: E402
from app.db.neo4j_client import Neo4jClient  # noqa: E402
from app.kb import (  # noqa: E402
    DEFAULT_KB_PATH,
    KnowledgeBase,
    KnowledgeBaseError,
    embedding_text,
    load_knowledge_base,
    validate,
)
from app.llm.embed import Embedder, EmbeddingError  # noqa: E402
from app.models import EdgeType  # noqa: E402

UPSERT_BATCH_SIZE = 100

CONSTRAINT = (
    "CREATE CONSTRAINT concept_id IF NOT EXISTS "
    "FOR (c:Concept) REQUIRE c.id IS UNIQUE"
)
UPSERT_NODES = """
UNWIND $rows AS row
MERGE (c:Concept {id: row.id})
SET c.title = row.title, c.level = row.level, c.domain = row.domain,
    c.summary = row.summary, c.description = row.description,
    c.tags = row.tags, c.aliases = row.aliases
"""
DELETE_STALE_NODES = "MATCH (c:Concept) WHERE NOT c.id IN $ids DETACH DELETE c"
DELETE_ALL_NODES = "MATCH (c:Concept) DETACH DELETE c"
DELETE_STALE_RELATIONSHIPS = """
MATCH (a:Concept)-[r]->(b:Concept)
WHERE NOT (a.id + '|' + type(r) + '|' + b.id) IN $keys
DELETE r
"""
COUNTS = """
MATCH (c:Concept)
WITH collect(c.id) AS ids
CALL { MATCH (:Concept)-[r]->(:Concept) RETURN count(r) AS relationships }
RETURN ids, relationships
"""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def edge_keys(kb: KnowledgeBase) -> list[str]:
    """Identity of every edge in the file, in the same form the delete query builds."""
    return [f"{e.source}|{e.type.value}|{e.target}" for e in kb.edges]


def plan_vector_changes(
    existing: dict[str, str | None], wanted: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Compare stored text hashes with the file. Returns (ids to embed, ids to delete)."""
    to_embed = [i for i, h in wanted.items() if existing.get(i) != h]
    to_delete = [i for i in existing if i not in wanted]
    return to_embed, to_delete


# --- Neo4j ---------------------------------------------------------------------


async def write_graph(neo4j: Neo4jClient, kb: KnowledgeBase, reset: bool) -> None:
    """One transaction: a failure leaves the graph unchanged."""
    node_rows = [n.model_dump() for n in kb.nodes]
    edges_by_type = {
        t: [e.model_dump(mode="json") for e in kb.edges if e.type is t] for t in EdgeType
    }

    async def work(tx) -> None:
        if reset:
            await tx.run(DELETE_ALL_NODES)
        else:
            await tx.run(DELETE_STALE_NODES, ids=[n.id for n in kb.nodes])
        await tx.run(UPSERT_NODES, rows=node_rows)
        await tx.run(DELETE_STALE_RELATIONSHIPS, keys=edge_keys(kb))
        for edge_type, rows in edges_by_type.items():
            if not rows:
                continue
            # The type name comes from the EdgeType enum, never from user input.
            await tx.run(
                "UNWIND $rows AS row "
                "MATCH (a:Concept {id: row.source}), (b:Concept {id: row.target}) "
                f"MERGE (a)-[r:{edge_type.value}]->(b) SET r.note = row.note",
                rows=rows,
            )

    async with neo4j.session() as session:
        await session.run(CONSTRAINT)
        await session.execute_write(work)


async def read_graph_counts(neo4j: Neo4jClient) -> tuple[set[str], int]:
    async with neo4j.session() as session:
        record = await (await session.run(COUNTS)).single()
    return set(record["ids"]), record["relationships"]


# --- ChromaDB ------------------------------------------------------------------


@dataclass
class VectorPlan:
    to_embed: list[str]
    to_delete: list[str]
    vectors: list[list[float]]
    texts: dict[str, str]
    hashes: dict[str, str]
    unchanged: int
    node_meta: dict[str, dict] = field(default_factory=dict)


async def prepare_vectors(
    store: ChromaStore, embedder: Embedder, kb: KnowledgeBase, reset: bool
) -> VectorPlan:
    """Decide what changed and embed it. Writes nothing."""
    texts = {n.id: embedding_text(n) for n in kb.nodes}
    hashes = {i: text_hash(t) for i, t in texts.items()}

    if reset:
        existing: dict[str, str | None] = {}
    else:
        collection = await asyncio.to_thread(store.open_collection, embedder.model)
        stored = await asyncio.to_thread(collection.get, include=["metadatas"])
        existing = {
            i: (m or {}).get("text_hash") for i, m in zip(stored["ids"], stored["metadatas"])
        }

    to_embed, to_delete = plan_vector_changes(existing, hashes)
    vectors = (
        await embedder.embed_documents([texts[i] for i in to_embed], patient=True) if to_embed else []
    )
    nodes = {n.id: n for n in kb.nodes}
    meta = {
        i: {
            "title": nodes[i].title,
            "level": nodes[i].level,
            "domain": nodes[i].domain,
            "text_hash": hashes[i],
        }
        for i in to_embed
    }
    return VectorPlan(
        to_embed, to_delete, vectors, texts, hashes, len(kb.nodes) - len(to_embed), meta
    )


async def commit_vectors(
    store: ChromaStore, model: str, plan: VectorPlan, reset: bool
) -> Collection:
    collection = await asyncio.to_thread(store.open_collection, model, reset)
    for start in range(0, len(plan.to_embed), UPSERT_BATCH_SIZE):
        ids = plan.to_embed[start : start + UPSERT_BATCH_SIZE]
        await asyncio.to_thread(
            collection.upsert,
            ids=ids,
            embeddings=plan.vectors[start : start + UPSERT_BATCH_SIZE],
            documents=[plan.texts[i] for i in ids],
            metadatas=[plan.node_meta[i] for i in ids],
        )
    if plan.to_delete:
        await asyncio.to_thread(collection.delete, ids=plan.to_delete)
    return collection


async def write_vectors(
    store: ChromaStore, embedder: Embedder, kb: KnowledgeBase, reset: bool
) -> tuple[int, int, int]:
    """Prepare and commit in one step. Returns (embedded, unchanged, removed)."""
    plan = await prepare_vectors(store, embedder, kb, reset)
    await commit_vectors(store, embedder.model, plan, reset)
    return len(plan.to_embed), plan.unchanged, len(plan.to_delete)


async def read_vector_ids(collection: Collection) -> set[str]:
    return set((await asyncio.to_thread(collection.get, include=[]))["ids"])


# --- Main ----------------------------------------------------------------------


async def run(args: argparse.Namespace) -> int:
    kb = load_knowledge_base(args.kb)
    report = validate(kb)
    print(f"Loaded {len(kb.nodes)} nodes and {len(kb.edges)} edges from {args.kb}")
    for w in report.warnings:
        print(f"  warning: {w}")
    if not report.ok:
        print(f"\n{len(report.errors)} error(s) found; nothing was written:")
        for e in report.errors:
            print(f"  error: {e}")
        return 1
    print(f"Validation passed ({len(report.warnings)} warning(s)).")
    if args.dry_run:
        return 0

    settings = get_settings()
    neo4j, store, embedder = Neo4jClient(settings), ChromaStore(settings), Embedder(settings)
    if not neo4j.is_configured:
        print("Neo4j is not configured: set the NEO4J_ values in .env")
        return 1
    if not embedder.is_configured:
        print("Embeddings are not configured: set EMBEDDING_MODEL and EMBEDDING_API_KEY in .env")
        return 1

    try:
        print("\nEmbedding changed nodes (nothing is written yet) ...")
        plan = await prepare_vectors(store, embedder, kb, args.reset)
        print(
            f"  to embed {len(plan.to_embed)}, unchanged {plan.unchanged}, "
            f"to remove {len(plan.to_delete)}"
        )
        print("Writing to Neo4j ...")
        await write_graph(neo4j, kb, args.reset)
        print("Writing to ChromaDB ...")
        collection = await commit_vectors(store, embedder.model, plan, args.reset)

        graph_ids, rel_count = await read_graph_counts(neo4j)
        vector_ids = await read_vector_ids(collection)
    finally:
        await neo4j.close()
        await embedder.aclose()

    expected = {n.id for n in kb.nodes}
    print("\nResult")
    print(f"  Neo4j:    {len(graph_ids)} nodes, {rel_count} relationships")
    print(f"  ChromaDB: {len(vector_ids)} vectors")
    if graph_ids == vector_ids == expected and rel_count == len(kb.edges):
        print("  Both stores match the file.")
        return 0
    print("  MISMATCH between the file and the stores:")
    for label, ids in (("Neo4j", graph_ids), ("ChromaDB", vector_ids)):
        print(f"    {label}: missing {sorted(expected - ids)[:5]}, extra {sorted(ids - expected)[:5]}")
    if rel_count != len(kb.edges):
        print(f"    relationships: expected {len(kb.edges)}, found {rel_count}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH, help="knowledge base JSON file")
    parser.add_argument("--reset", action="store_true", help="wipe both stores first")
    parser.add_argument("--dry-run", action="store_true", help="validate only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    try:
        return asyncio.run(run(args))
    except (KnowledgeBaseError, EmbeddingError, ChromaStoreError) as exc:
        print(f"\n{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
