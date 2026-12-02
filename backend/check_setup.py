"""Check that this machine is ready to run WissenGraph, and say how to fix what is not.

    python backend/check_setup.py          checks everything that needs no paid call, plus one
                                           embedding call to prove the embedding key works
    python backend/check_setup.py --llm    also asks the default answer model for one token
    python backend/check_setup.py --offline  only the checks that need no network

Exit code 0 means no failures (warnings are fine); 1 means something must be fixed first.
"""

import argparse
import asyncio
import importlib
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import ROOT_DIR, get_settings  # noqa: E402
from app.kb import embedding_text, load_knowledge_base, validate  # noqa: E402
from app.kb import KnowledgeBaseError  # noqa: E402

LLM_PROBE_TOKENS = 32
PASS, WARN, FAIL = "ok  ", "warn", "FAIL"
results: list[tuple[str, str, str]] = []  # (level, what, fix)


def record(level: str, what: str, fix: str = "") -> None:
    results.append((level, what, fix))
    print(f"[{level}] {what}")
    if fix and level != PASS:
        print(f"       -> {fix}")


def check_python_and_packages() -> None:
    if sys.version_info >= (3, 12):
        record(PASS, f"Python {sys.version_info.major}.{sys.version_info.minor}")
    else:
        record(FAIL, f"Python {sys.version_info.major}.{sys.version_info.minor} is too old", "install Python 3.12 or newer")
    missing = []
    for module in ("fastapi", "uvicorn", "pydantic_settings", "neo4j", "chromadb", "google.genai",
                   "litellm", "rank_bm25", "httpx", "certifi"):
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    if missing:
        record(FAIL, f"missing packages: {', '.join(missing)}",
               "activate the virtual environment, then: pip install -r backend/requirements.txt")
    else:
        record(PASS, "Python packages installed")


def check_env(settings) -> dict[str, bool]:
    """Which groups of settings are filled in."""
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        record(PASS, ".env found")
    else:
        record(FAIL, ".env not found", "copy .env.example to .env at the project root and fill it in")

    groups = {
        "neo4j": all([settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password]),
        "embedding": bool(settings.embedding_model)
        and (settings.embedding_model.startswith("local/") or bool(settings.embedding_api_key)),
        "llm": all([settings.default_llm_model, settings.default_llm_api_key]),
    }
    if groups["neo4j"]:
        record(PASS, "AuraDB credentials set")
    else:
        record(FAIL, "AuraDB credentials missing", "set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD (and NEO4J_DATABASE if Aura gave one) in .env")
    if groups["embedding"]:
        record(PASS, f"embedding model set ({settings.embedding_model})")
    else:
        record(FAIL, "embedding model or key missing", "set EMBEDDING_MODEL (and EMBEDDING_API_KEY unless it starts with local/) in .env")
    if groups["llm"]:
        record(PASS, f"default answer model set ({settings.default_llm_model})")
    else:
        record(WARN, "no default answer model", "set DEFAULT_LLM_MODEL and DEFAULT_LLM_API_KEY, or every user must add their own key")
    return groups


def check_knowledge_base():
    try:
        kb = load_knowledge_base()
    except KnowledgeBaseError as exc:
        record(FAIL, f"knowledge base unreadable: {exc}", "fix data/knowledge_base.json")
        return None
    report = validate(kb)
    if report.errors:
        record(FAIL, f"knowledge base has {len(report.errors)} error(s): {report.errors[0]}", "run: python backend/ingest.py --dry-run")
        return None
    note = f" ({len(report.warnings)} modelling warning(s)); run ingest.py --dry-run to read them" if report.warnings else ""
    record(PASS, f"knowledge base valid: {len(kb.nodes)} nodes, {len(kb.edges)} edges{note}")
    return kb


Result = tuple[str, str, str]  # (level, what, fix)


async def _check_neo4j(settings, kb) -> list[Result]:
    from app.db.neo4j_client import Neo4jClient
    from ingest import read_graph_counts

    neo4j = Neo4jClient(settings)
    try:
        health = await neo4j.health()
        if health.status != "ok":
            return [(FAIL, f"AuraDB: {health.detail}", "check the credentials; if the instance is paused, resume it in the Aura console")]
        if kb is None:
            return [(PASS, "AuraDB reachable", "")]
        ids, rels = await read_graph_counts(neo4j)
        want = {n.id for n in kb.nodes}
        if ids == want and rels == len(kb.edges):
            return [(PASS, f"AuraDB reachable and loaded ({len(ids)} nodes, {rels} relationships)", "")]
        return [(FAIL, f"AuraDB holds {len(ids)} nodes / {rels} relationships, the file has {len(want)} / {len(kb.edges)}",
                 "run: python backend/ingest.py")]
    except Exception as exc:  # the check must report, not crash
        return [(FAIL, f"AuraDB query failed ({type(exc).__name__})", "run: python backend/ingest.py")]
    finally:
        await neo4j.close()


async def _check_chroma(settings, kb) -> list[Result]:
    from app.db.chroma_client import ChromaStore, ChromaStoreError
    from ingest import text_hash

    store = ChromaStore(settings)
    try:
        collection = await asyncio.to_thread(store.open_collection, settings.embedding_model)
        stored = await asyncio.to_thread(collection.get, include=["metadatas"])
        have = {i: (m or {}).get("text_hash") for i, m in zip(stored["ids"], stored["metadatas"])}
        if kb is None:
            return [(PASS, f"ChromaDB holds {len(have)} vectors", "")]
        want = {n.id: text_hash(embedding_text(n)) for n in kb.nodes}
        stale = [i for i, h in want.items() if have.get(i) != h]
        extra = [i for i in have if i not in want]
        if not have:
            return [(FAIL, "ChromaDB is empty", "run: python backend/ingest.py")]
        if stale or extra:
            return [(FAIL, f"ChromaDB is out of date ({len(stale)} missing or changed, {len(extra)} extra)",
                     "run: python backend/ingest.py (only changed nodes are re-embedded)")]
        return [(PASS, f"ChromaDB vectors match the knowledge base ({len(have)})", "")]
    except ChromaStoreError as exc:
        return [(FAIL, str(exc), "run: python backend/ingest.py --reset")]
    except Exception as exc:
        return [(FAIL, f"ChromaDB check failed ({type(exc).__name__})", "check CHROMA_PATH, or run: python backend/ingest.py --reset")]


async def _check_embedding(settings) -> list[Result]:
    from app.llm.embed import Embedder, EmbeddingError

    embedder = Embedder(settings)
    try:
        vector = await embedder.embed_query("system design")
        return [(PASS, f"embedding API works ({len(vector)} dimensions)", "")]
    except EmbeddingError as exc:
        return [(FAIL, f"embedding API: {exc}", "check EMBEDDING_API_KEY and EMBEDDING_MODEL; on a rate limit or daily quota, wait and retry")]
    finally:
        await embedder.aclose()


async def _check_llm(settings) -> list[Result]:
    import litellm

    try:
        # Reasoning models can spend a tiny token budget on thinking and return nothing, or reject
        # settings such as max_tokens, so allow a few tokens and let LiteLLM drop what is unsupported.
        await litellm.acompletion(
            model=settings.default_llm_model, api_key=settings.default_llm_api_key.get_secret_value(),
            messages=[{"role": "user", "content": "Say hi."}], max_tokens=LLM_PROBE_TOKENS, timeout=45,
            drop_params=True,
        )
        return [(PASS, "default answer model responds", "")]
    except Exception as exc:  # the message may hold the key, so only the type is shown
        return [(FAIL, f"default answer model call failed ({type(exc).__name__})",
                 "check DEFAULT_LLM_MODEL (needs a provider prefix such as openrouter/) and DEFAULT_LLM_API_KEY")]


async def check_services(settings, kb, groups, run_llm: bool) -> None:
    """The service checks do not depend on each other, so they run together. Results are
    printed afterwards in a fixed order."""
    jobs = []
    if groups["neo4j"]:
        jobs.append(_check_neo4j(settings, kb))
    if groups["embedding"]:
        jobs.append(_check_chroma(settings, kb))
        jobs.append(_check_embedding(settings))
    if run_llm and groups["llm"]:
        jobs.append(_check_llm(settings))
    for group in await asyncio.gather(*jobs):
        for level, what, fix in group:
            record(level, what, fix)


async def main(offline: bool, run_llm: bool) -> int:
    settings = get_settings()
    check_python_and_packages()
    groups = check_env(settings)
    kb = check_knowledge_base()
    if offline:
        print("\n(skipping network checks: --offline)")
    else:
        await check_services(settings, kb, groups, run_llm)

    fails = sum(1 for level, _, _ in results if level == FAIL)
    warns = sum(1 for level, _, _ in results if level == WARN)
    print(f"\n{len(results) - fails - warns} passed, {warns} warning(s), {fails} failed")
    if fails == 0:
        print("Ready: start the API with  uvicorn app.main:app --app-dir backend  and the web app with  npm run dev  in frontend/")
    return 1 if fails else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--llm", action="store_true", help="also call the default answer model once")
    parser.add_argument("--offline", action="store_true", help="skip every network check")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.offline, args.llm)))
