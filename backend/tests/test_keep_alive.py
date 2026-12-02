import asyncio
import logging

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

import keep_alive
from app import main
from app.config import ROOT_DIR
from app.db import neo4j_client
from app.db.neo4j_client import KEEP_ALIVE_QUERY, Neo4jClient, keep_alive_loop

SECRET_URI = "neo4j+s://user-secret-host.example"
SECRET_PASSWORD = "hunter2-very-secret"


def configured(settings, **extra):
    return settings.model_copy(update={
        "neo4j_uri": SECRET_URI, "neo4j_username": "neo4j", "neo4j_password": SecretStr(SECRET_PASSWORD), **extra,
    })


class FakeResult:
    def __init__(self):
        self.consumed = False

    async def consume(self):
        self.consumed = True


class FakeSession:
    def __init__(self, log, fail=None):
        self.log, self.fail = log, fail

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, query, **params):
        if self.fail:
            raise self.fail
        result = FakeResult()
        self.log.append((query, result))
        return result


def client_with_session(settings, fail=None):
    log: list = []
    client = Neo4jClient(configured(settings))
    client.session = lambda: FakeSession(log, fail)  # no driver, no network
    return client, log


# --- the query ------------------------------------------------------------------------------


def test_the_keep_alive_query_writes_and_deletes_its_own_label_only():
    q = KEEP_ALIVE_QUERY
    assert "CREATE" in q and "DELETE" in q and ":KeepAlive" in q
    assert ":Concept" not in q  # never touches the data that ingest.py and check_setup.py count


def test_keep_alive_runs_the_write_and_waits_for_it(blank_settings):
    client, log = client_with_session(blank_settings)
    asyncio.run(client.keep_alive())
    assert [q for q, _ in log] == [KEEP_ALIVE_QUERY]
    assert log[0][1].consumed is True


def test_keep_alive_refuses_to_run_without_credentials(blank_settings):
    with pytest.raises(RuntimeError, match="credentials are missing"):
        asyncio.run(Neo4jClient(blank_settings).keep_alive())


# --- the script -----------------------------------------------------------------------------


def run_script(monkeypatch, settings, client=None):
    monkeypatch.setattr(keep_alive, "get_settings", lambda: settings)
    if client is not None:
        monkeypatch.setattr(keep_alive, "Neo4jClient", lambda s: client)
    return asyncio.run(keep_alive.main())


def test_the_script_exits_zero_on_success(blank_settings, monkeypatch, capsys):
    client, log = client_with_session(blank_settings)
    assert run_script(monkeypatch, configured(blank_settings), client) == 0
    assert len(log) == 1 and "succeeded" in capsys.readouterr().out


def test_the_script_exits_one_without_config_and_names_only_variables(blank_settings, monkeypatch, capsys):
    assert run_script(monkeypatch, blank_settings) == 1
    err = capsys.readouterr().err
    assert "NEO4J_URI" in err and "NEO4J_PASSWORD" in err


def test_a_driver_error_exits_one_without_leaking_credentials(blank_settings, monkeypatch, capsys):
    boom = ConnectionError(f"cannot reach {SECRET_URI} as neo4j with {SECRET_PASSWORD}")
    client, _ = client_with_session(blank_settings, fail=boom)
    assert run_script(monkeypatch, configured(blank_settings), client) == 1
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert "ConnectionError" in text
    assert SECRET_PASSWORD not in text and "user-secret-host" not in text


def test_the_script_closes_the_client_even_on_failure(blank_settings, monkeypatch):
    client, _ = client_with_session(blank_settings, fail=RuntimeError("x"))
    closed = []

    async def close():
        closed.append(True)

    client.close = close
    assert run_script(monkeypatch, configured(blank_settings), client) == 1
    assert closed == [True]


# --- the in-app loop --------------------------------------------------------------------------


class CountingClient:
    def __init__(self, fail_first=False):
        self.calls, self.fail_first = 0, fail_first

    async def keep_alive(self):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise ConnectionError(f"{SECRET_URI} {SECRET_PASSWORD}")


def test_the_loop_calls_keep_alive_each_interval_and_cancels_cleanly():
    async def go():
        client = CountingClient()
        task = asyncio.create_task(keep_alive_loop(client, 0.01))
        await asyncio.sleep(0.08)
        task.cancel()
        results = await asyncio.gather(task, return_exceptions=True)
        return client.calls, results[0]

    calls, outcome = asyncio.run(go())
    assert calls >= 2
    assert isinstance(outcome, asyncio.CancelledError)


def test_a_failed_keep_alive_is_logged_without_secrets_and_the_loop_continues(caplog):
    async def go():
        client = CountingClient(fail_first=True)
        task = asyncio.create_task(keep_alive_loop(client, 0.01))
        await asyncio.sleep(0.08)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return client.calls

    with caplog.at_level(logging.WARNING, logger=neo4j_client.logger.name):
        calls = asyncio.run(go())
    assert calls >= 2  # it kept going after the first failure
    assert "keep-alive failed (ConnectionError)" in caplog.text
    assert SECRET_PASSWORD not in caplog.text and "user-secret-host" not in caplog.text


# --- lifespan -----------------------------------------------------------------------------------


@pytest.fixture
def lifespan_probe(monkeypatch):
    """Replace the loop and the warm-up so no network is touched; record what happens to the loop."""
    events = {"started": 0, "cancelled": 0, "interval": None}

    async def fake_loop(client, interval):
        events["started"] += 1
        events["interval"] = interval
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events["cancelled"] += 1
            raise

    async def no_warmup(app, settings):
        return None

    monkeypatch.setattr(main, "keep_alive_loop", fake_loop)
    monkeypatch.setattr(main, "_warm_up", no_warmup)
    return events


def test_the_loop_is_off_by_default(blank_settings, monkeypatch, lifespan_probe):
    monkeypatch.setattr(main, "get_settings", lambda: configured(blank_settings))
    with TestClient(main.app):
        pass
    assert lifespan_probe["started"] == 0


def test_the_loop_needs_credentials_even_when_enabled(blank_settings, monkeypatch, lifespan_probe):
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings.model_copy(update={"enable_neo4j_keepalive": True}))
    with TestClient(main.app):
        pass
    assert lifespan_probe["started"] == 0


def test_an_enabled_loop_starts_with_the_app_and_is_cancelled_on_shutdown(blank_settings, monkeypatch, lifespan_probe):
    settings = configured(blank_settings, enable_neo4j_keepalive=True, neo4j_keepalive_hours=12)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app):
        assert lifespan_probe["started"] == 1
        assert lifespan_probe["cancelled"] == 0  # still running while the app is up
    assert lifespan_probe["cancelled"] == 1  # stopped cleanly at shutdown
    assert lifespan_probe["interval"] == 12 * 3600


def test_the_interval_has_a_floor_so_a_typo_cannot_hammer_the_database(blank_settings, monkeypatch, lifespan_probe):
    settings = configured(blank_settings, enable_neo4j_keepalive=True, neo4j_keepalive_hours=0.0001)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app):
        pass
    assert lifespan_probe["interval"] >= 60


# --- the workflow ---------------------------------------------------------------------------------


def test_the_workflow_runs_daily_by_hand_and_only_reads_secrets_into_the_script_step():
    wf = yaml.safe_load((ROOT_DIR / ".github/workflows/aura-keepalive.yml").read_text(encoding="utf-8"))
    triggers = wf.get(True) or wf["on"]  # YAML parses a bare `on` key as True
    assert triggers["schedule"][0]["cron"] == "0 3 * * *" and "workflow_dispatch" in triggers
    steps = wf["jobs"]["keep-alive"]["steps"]
    run_step = next(s for s in steps if "keep_alive.py" in s.get("run", ""))
    assert set(run_step["env"]) == {"NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"}
    assert all(v.startswith("${{ secrets.") for v in run_step["env"].values())
    assert wf["permissions"] == {"contents": "read"}


# --- Render keep-awake ----------------------------------------------------------------------------


def test_the_render_blueprint_health_checks_the_dependency_free_route_and_keeps_secrets_out_of_git():
    spec = yaml.safe_load((ROOT_DIR / "render.yaml").read_text(encoding="utf-8"))
    service = spec["services"][0]
    assert service["healthCheckPath"] == "/api/ping"  # /api/health would fail a deploy while AuraDB is paused
    assert "$PORT" in service["startCommand"] and "0.0.0.0" in service["startCommand"]
    secrets = [e for e in service["envVars"] if e["key"] not in ("PYTHON_VERSION",)]
    assert secrets and all(e.get("sync") is False and "value" not in e for e in secrets)
    assert {e["key"] for e in secrets} >= {"NEO4J_URI", "NEO4J_PASSWORD", "EMBEDDING_API_KEY", "DEFAULT_LLM_API_KEY"}


def test_the_keep_awake_workflow_pings_the_light_route_every_ten_minutes_with_no_permissions():
    wf = yaml.safe_load((ROOT_DIR / ".github/workflows/render-keepawake.yml").read_text(encoding="utf-8"))
    triggers = wf.get(True) or wf["on"]
    assert triggers["schedule"][0]["cron"] == "*/10 * * * *" and "workflow_dispatch" in triggers
    assert wf["permissions"] == {}
    step = wf["jobs"]["ping"]["steps"][0]
    assert step["env"] == {"RENDER_PING_URL": "${{ secrets.RENDER_PING_URL }}"}
    assert "/api/health" not in step["run"]
    assert "exit 0" in step["run"]  # no secret yet: succeed quietly instead of failing every 10 minutes
