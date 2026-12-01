from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import main
from app.db.neo4j_client import Neo4jClient
from app.models import ComponentHealth


def test_health_is_degraded_without_neo4j_credentials(blank_settings, monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)

    with TestClient(main.app) as client:
        response = client.get("/api/health")

    body = response.json()
    assert response.status_code == 503
    assert body["status"] == "degraded"
    assert body["neo4j"]["status"] == "not_configured"
    assert body["chromadb"]["status"] == "ok"


def test_health_is_ok_when_both_stores_answer(blank_settings, monkeypatch):
    async def healthy(self):
        return ComponentHealth(status="ok")

    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    monkeypatch.setattr(Neo4jClient, "health", healthy)

    with TestClient(main.app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unreachable_neo4j_reports_error_without_leaking_password(
    blank_settings, monkeypatch
):
    settings = blank_settings.model_copy(
        update={
            "neo4j_uri": "bolt://127.0.0.1:1",
            "neo4j_username": "neo4j",
            "neo4j_password": SecretStr("super-secret"),
            "neo4j_timeout_seconds": 2.0,
        }
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)

    with TestClient(main.app) as client:
        response = client.get("/api/health")

    assert response.json()["neo4j"]["status"] == "error"
    assert "super-secret" not in response.text


def test_startup_warm_up_never_fails_startup(blank_settings, monkeypatch):
    async def broken(self):
        raise RuntimeError("AuraDB down")

    blank_settings.embedding_model = "m"
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    monkeypatch.setattr(Neo4jClient, "health", broken)
    monkeypatch.setattr(
        main.ChromaStore, "_search_collection",
        lambda self, model: (_ for _ in ()).throw(RuntimeError("no collection")),
    )
    with TestClient(main.app) as client:
        assert client.app.state.deps is not None  # started normally despite failing warm-up
