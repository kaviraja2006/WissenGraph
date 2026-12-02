"""Load data/knowledge_base.json into Neo4j and ChromaDB.

    python backend/ingest.py             validate, then update both stores
    python backend/ingest.py --dry-run   validate only; no network calls
    python backend/ingest.py --reset     wipe both stores first (needed after
                                         changing the embedding model)
    python backend/ingest.py --cache-only
                                         never call the embedding API: take vectors from
                                         data/kb_embeddings.json, fail if one is missing
                                         (use this for deploy builds)
    python backend/ingest.py --export-from-chroma
                                         write data/kb_embeddings.json from the local
                                         ChromaDB; no API or Neo4j calls

Safe to re-run: nodes and edges are merged by identity, the file is the source of
truth (anything no longer in it is removed), and only new or changed nodes are sent to
the embedding API (and not even those when data/kb_embeddings.json already holds the
vector for that exact text). Embeddings are computed BEFORE anything is written, so an embedding
failure leaves both stores untouched.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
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

# Portable copy of the vectors, committed to Git so a deploy never has to call the embedding API.
# JSON rather than the .chroma folder: Chroma's SQLite/HNSW files are binary and tied to the
# machine that wrote them, while this file is plain text that diffs one node per line.
DEFAULT_CACHE_PATH = DEFAULT_KB_PATH.parent / "kb_embeddings.json"
CACHE_DECIMALS = 8  # float32 precision is about 7 digits; more only makes the file bigger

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


# --- embedding cache -------------------------------------------------------------


class CacheMissError(RuntimeError):
    """--cache-only was asked to embed something the cache does not have."""


Cache = dict[str, tuple[str, list[float]]]  # node id -> (text hash, vector)


def load_embedding_cache(path: Path | None, model: str) -> Cache:
    """The cached vectors for `model`. A missing file, another model, or a damaged file gives {}
    so the caller falls back to embedding instead of trusting vectors it cannot vouch for."""
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("embedding_model") != model:
            return {}
        return {
            node_id: (entry["text_hash"], entry["embedding"])
            for node_id, entry in data["vectors"].items()
            if isinstance(entry.get("text_hash"), str)
            and isinstance(entry.get("embedding"), list)
            and entry["embedding"]
        }
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        logging.getLogger(__name__).warning("Embedding cache %s is unreadable; ignoring it", path)
        return {}


def save_embedding_cache(path: Path, model: str, entries: Cache) -> bool:
    """Write the cache, one node per line so Git diffs stay readable. Returns False (and leaves
    the file alone) when it already holds exactly these entries."""
    lines = [
        f"{json.dumps(i)}: "
        + json.dumps(
            {"text_hash": h, "embedding": [round(float(x), CACHE_DECIMALS) for x in vec]},
            separators=(",", ":"),
        )
        for i, (h, vec) in sorted(entries.items())
    ]
    text = (
        '{"embedding_model": ' + json.dumps(model) + ', "vectors": {\n'
        + ",\n".join(lines) + "\n}}\n"
    )
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return True


async def export_cache(
    store: ChromaStore, model: str, kb: KnowledgeBase, cache_path: Path
) -> tuple[int, list[str], bool]:
    """Write the vectors for the current file to the cache, using what the local ChromaDB (and
    the existing cache) already hold. Makes no API call. Only vectors whose stored text hash
    matches the file's current text are exported. Returns (exported, missing ids, file changed)."""
    hashes = {n.id: text_hash(embedding_text(n)) for n in kb.nodes}
    entries: Cache = {
        i: e for i, e in load_embedding_cache(cache_path, model).items() if hashes.get(i) == e[0]
    }
    collection = await asyncio.to_thread(store.open_collection, model)
    stored = await asyncio.to_thread(collection.get, include=["embeddings", "metadatas"])
    for i, meta, vector in zip(stored["ids"], stored["metadatas"], stored["embeddings"]):
        if hashes.get(i) is not None and hashes[i] == (meta or {}).get("text_hash"):
            entries[i] = (hashes[i], [float(x) for x in vector])
    missing = [i for i in hashes if i not in entries]
    changed = save_embedding_cache(cache_path, model, {i: entries[i] for i in hashes if i in entries})
    return len(hashes) - len(missing), missing, changed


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
    from_cache: int = 0  # of to_embed, how many came from the cache instead of the API


async def prepare_vectors(
    store: ChromaStore,
    embedder: Embedder,
    kb: KnowledgeBase,
    reset: bool,
    cache_path: Path | None = None,
    cache_only: bool = False,
) -> VectorPlan:
    """Decide what changed and get its vectors: from the cache when it holds the same text for
    the same model, from the API otherwise. Writes nothing. `cache_path=None` (the default, so
    tests never touch the real file) means no cache; `cache_only` raises instead of calling
    the API."""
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
    cache = load_embedding_cache(cache_path, embedder.model)
    cached = {i: cache[i][1] for i in to_embed if i in cache and cache[i][0] == hashes[i]}
    missing = [i for i in to_embed if i not in cached]
    if missing and cache_only:
        shown = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        raise CacheMissError(
            f"--cache-only: {len(missing)} node(s) have no matching vector in the embedding cache "
            f"({shown}). The knowledge base or EMBEDDING_MODEL changed since the cache was made. "
            "Run `python backend/ingest.py` locally, commit data/kb_embeddings.json, and deploy again."
        )
    fresh = (
        await embedder.embed_documents([texts[i] for i in missing], patient=True) if missing else []
    )
    by_id = {**cached, **dict(zip(missing, fresh))}
    vectors = [by_id[i] for i in to_embed]  # the original order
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
        to_embed, to_delete, vectors, texts, hashes, len(kb.nodes) - len(to_embed), meta, len(cached)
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
    store: ChromaStore,
    embedder: Embedder,
    kb: KnowledgeBase,
    reset: bool,
    cache_path: Path | None = None,
    cache_only: bool = False,
) -> tuple[int, int, int]:
    """Prepare and commit in one step. Returns (written, unchanged, removed); `written` counts
    vectors taken from the cache as well as freshly embedded ones."""
    plan = await prepare_vectors(store, embedder, kb, reset, cache_path, cache_only)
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
    cache_only = args.cache_only
    if args.export_from_chroma:
        if not settings.embedding_model:
            print("Set EMBEDDING_MODEL in .env: the cache is stored per model")
            return 1
        return await export_from_chroma(store, embedder, kb, args.cache_path)
    if not neo4j.is_configured:
        print("Neo4j is not configured: set the NEO4J_ values in .env")
        return 1
    # --cache-only never calls the API, so it needs the model name but not the API key.
    if not (embedder.is_configured or (cache_only and settings.embedding_model)):
        print("Embeddings are not configured: set EMBEDDING_MODEL and EMBEDDING_API_KEY in .env")
        return 1

    try:
        print("\nPreparing vectors (nothing is written yet) ...")
        plan = await prepare_vectors(store, embedder, kb, args.reset, args.cache_path, cache_only)
        print(
            f"  to write {len(plan.to_embed)} ({plan.from_cache} from the cache, "
            f"{len(plan.to_embed) - plan.from_cache} embedded by the API), "
            f"unchanged {plan.unchanged}, to remove {len(plan.to_delete)}"
        )
        print("Writing to Neo4j ...")
        await write_graph(neo4j, kb, args.reset)
        print("Writing to ChromaDB ...")
        collection = await commit_vectors(store, embedder.model, plan, args.reset)

        graph_ids, rel_count = await read_graph_counts(neo4j)
        vector_ids = await read_vector_ids(collection)
        if not cache_only:  # keep the committed cache in step with what was just written
            _, _, changed = await export_cache(store, embedder.model, kb, args.cache_path)
            if changed:
                print(f"Updated {args.cache_path.name}: commit it so deploys need no embedding calls.")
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


async def export_from_chroma(
    store: ChromaStore, embedder: Embedder, kb: KnowledgeBase, cache_path: Path
) -> int:
    """No API and no Neo4j: copy the vectors already in the local ChromaDB into the cache."""
    print(f"\nExporting vectors from the local ChromaDB to {cache_path} ...")
    exported, missing, changed = await export_cache(store, embedder.model, kb, cache_path)
    state = "file written" if changed else "file already up to date"
    print(f"  {exported} of {len(kb.nodes)} nodes exported ({state}).")
    if missing:
        print(
            f"  {len(missing)} node(s) have no vector in ChromaDB for their current text "
            f"({', '.join(missing[:5])}). Run `python backend/ingest.py` first."
        )
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH, help="knowledge base JSON file")
    parser.add_argument("--reset", action="store_true", help="wipe both stores first")
    parser.add_argument("--dry-run", action="store_true", help="validate only")
    parser.add_argument(
        "--cache-only", action="store_true",
        help="take vectors only from the embedding cache; fail instead of calling the API",
    )
    parser.add_argument(
        "--export-from-chroma", action="store_true",
        help="write the embedding cache from the local ChromaDB (no API or Neo4j calls)",
    )
    parser.add_argument(
        "--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="embedding cache JSON file"
    )
    args = parser.parse_args()
    if args.cache_only and args.export_from_chroma:
        parser.error("--cache-only and --export-from-chroma cannot be combined")
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    try:
        return asyncio.run(run(args))
    except (KnowledgeBaseError, EmbeddingError, ChromaStoreError, CacheMissError) as exc:
        print(f"\n{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
