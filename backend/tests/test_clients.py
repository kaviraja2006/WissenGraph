import threading
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import SecretStr

from app.db import chroma_client
from app.db.chroma_client import ChromaStore
from app.db.neo4j_client import Neo4jClient, driver_target


def test_chroma_client_is_created_once_across_threads(blank_settings, monkeypatch):
    created = []
    start = threading.Barrier(8)

    def slow_client(**kwargs):
        time.sleep(0.05)  # widen the window in which a race could happen
        created.append(object())
        return created[-1]

    monkeypatch.setattr(chroma_client.chromadb, "PersistentClient", slow_client)
    store = ChromaStore(blank_settings)

    def get_client(_):
        start.wait()
        return store.client

    with ThreadPoolExecutor(max_workers=8) as pool:
        clients = list(pool.map(get_client, range(8)))

    assert len(created) == 1
    assert all(client is created[0] for client in clients)


def test_secure_schemes_use_certifi_bundle_with_verification():
    uri, options = driver_target("neo4j+s://abc.databases.neo4j.io")

    assert uri == "neo4j://abc.databases.neo4j.io"
    assert options["encrypted"] is True
    assert options["trusted_certificates"] is not None


def test_other_schemes_are_left_alone():
    assert driver_target("bolt://localhost:7687") == ("bolt://localhost:7687", {})


def test_empty_neo4j_password_counts_as_not_configured(blank_settings):
    settings = blank_settings.model_copy(
        update={
            "neo4j_uri": "neo4j+s://example.invalid",
            "neo4j_username": "neo4j",
            "neo4j_password": SecretStr(""),
        }
    )

    assert not Neo4jClient(settings).is_configured


def test_search_returns_similarity_and_reuses_the_collection(blank_settings):
    import asyncio

    store = ChromaStore(blank_settings)
    coll = store.open_collection("m")
    coll.upsert(ids=["a", "b"], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    fresh = ChromaStore(blank_settings)  # first search must not deadlock on the client lock
    hits = asyncio.run(asyncio.wait_for(fresh.search("m", [1.0, 0.0], 5), timeout=10))
    assert [h[0] for h in hits] == ["a", "b"]
    assert hits[0][1] == 1.0 and hits[1][1] == 0.0

    opened = []
    real = fresh.open_collection
    fresh.open_collection = lambda *a, **k: opened.append(1) or real(*a, **k)
    asyncio.run(fresh.search("m", [1.0, 0.0], 5))
    assert opened == []  # cached handle: no second lookup


def test_relative_chroma_path_resolves_from_the_project_root(monkeypatch):
    from app.config import ROOT_DIR, Settings

    monkeypatch.setenv("CHROMA_PATH", "backend/.chroma-local")
    assert Settings().chroma_path == ROOT_DIR / "backend" / ".chroma-local"


def test_importing_litellm_cannot_override_the_chosen_settings_file(tmp_path, monkeypatch):
    """litellm reads .env into os.environ on import unless LITELLM_MODE=PRODUCTION."""
    import os

    import app.config  # noqa: F401  (sets the mode before anything imports litellm)

    assert os.environ["LITELLM_MODE"] == "PRODUCTION"
