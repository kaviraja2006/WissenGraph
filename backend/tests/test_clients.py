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
