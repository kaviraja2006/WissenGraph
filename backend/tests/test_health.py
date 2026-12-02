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


def test_ping_answers_get_and_head_even_when_the_databases_are_down(blank_settings, monkeypatch):
    # Neo4j is not configured at all, so /api/health is degraded; /api/ping must not care.
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)

    with TestClient(main.app) as client:
        assert client.get("/api/health").status_code == 503
        get = client.get("/api/ping")
        head = client.head("/api/ping")

    assert get.status_code == 200 and get.json() == {"status": "ok"}
    assert head.status_code == 200 and head.content == b""


def test_ping_makes_no_database_or_embedding_calls_and_skips_the_usage_limiter(blank_settings, monkeypatch):
    calls = []

    async def spy(self, *a, **k):
        calls.append("called")
        raise AssertionError("ping must not touch the databases")

    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    monkeypatch.setattr(Neo4jClient, "health", spy)
    monkeypatch.setattr(Neo4jClient, "session", spy)

    async def no_warmup(app, settings):
        return None

    monkeypatch.setattr(main, "_warm_up", no_warmup)  # the startup warm-up is not a request
    with TestClient(main.app) as client:
        client.app.state.limiter = main.UsageLimiter(1, 1)  # one request allowed in total
        client.app.state.chroma.health = spy
        responses = [client.get("/api/ping") for _ in range(25)]

    assert all(r.status_code == 200 for r in responses)  # never rate limited
    assert calls == []



# --- CORS ---------------------------------------------------------------------------


def test_allowed_origins_cover_local_and_deployed_and_extras(blank_settings):
    blank_settings.cors_origins = "https://preview.example.app/, https://other.example.app"
    origins = blank_settings.allowed_origins
    assert "http://localhost:5173" in origins and "https://wissen-graph.netlify.app" in origins
    assert "https://preview.example.app" in origins and "https://other.example.app" in origins
    assert len(origins) == len(set(origins))


def test_preflight_from_the_deployed_app_is_allowed_and_unknown_origins_are_not():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    ask = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type,x-llm-api-key"}
    ok = client.options("/api/query", headers={"Origin": "https://wissen-graph.netlify.app", **ask})
    assert ok.headers["access-control-allow-origin"] == "https://wissen-graph.netlify.app"
    bad = client.options("/api/query", headers={"Origin": "https://evil.example", **ask})
    assert "access-control-allow-origin" not in bad.headers
