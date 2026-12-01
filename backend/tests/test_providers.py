import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm import providers
from app.llm.providers import (
    ProviderError,
    filter_models,
    is_approved,
    load_catalog,
    target_model,
    verified_models,
)

KEY = "sk-test-key-123"


def run(coro):
    return asyncio.run(coro)


def ids(options):
    return [o.id for o in options]


# --- catalog filter ---------------------------------------------------------------------


def test_the_shipped_catalog_covers_every_provider():
    assert set(load_catalog()) == set(providers.PROVIDERS)


def test_filter_keeps_only_approved_models_and_lists_recommended_first():
    available = ["claude-3-haiku-20240307", "claude-opus-5-5", "claude-sonnet-5-5", "text-embedding-x", "claude-fable-5-2"]
    got = filter_models("anthropic", available)
    assert ids(got) == ["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]
    assert [o.recommended for o in got] == [True, False, False]


def test_exclude_patterns_beat_allow_patterns():
    assert is_approved("openai", "gpt-5-mini")
    assert not is_approved("openai", "gpt-5-mini-transcribe")
    assert not is_approved("openai", "gpt-4o")
    assert not is_approved("nope", "gpt-5")


def test_matching_is_case_insensitive_and_labels_drop_the_vendor():
    got = filter_models("openrouter", ["Anthropic/Claude-Sonnet-5-5"])
    assert got[0].label == "Claude-Sonnet-5-5"


def test_target_model_uses_the_litellm_prefix():
    assert target_model("nvidia_nim", "nvidia/x") == "nvidia_nim/nvidia/x"
    assert target_model("openrouter", "a/b") == "openrouter/a/b"


# --- provider calls (mocked transport) ----------------------------------------------------


_CLIENT: dict[str, httpx.AsyncClient] = {}
CALLS: list[httpx.Request] = []


def mock_provider(monkeypatch, handler):
    """Every provider call goes to `handler`; calls are recorded in CALLS."""
    def recording(req):
        CALLS.append(req)
        return handler(req)

    _CLIENT["c"] = httpx.AsyncClient(transport=httpx.MockTransport(recording))
    return _CLIENT["c"]


@pytest.fixture(autouse=True)
def fresh_state():
    providers.public_lists.clear()
    CALLS.clear()
    yield
    providers.public_lists.clear()


def test_openai_lists_and_filters_models(monkeypatch):
    def handler(req):
        assert req.url.host == "api.openai.com" and req.headers["authorization"] == f"Bearer {KEY}"
        return httpx.Response(200, json={"data": [{"id": "gpt-5"}, {"id": "gpt-4o"}, {"id": "whisper-1"}]})

    mock_provider(monkeypatch, handler)
    assert ids(run(verified_models("openai", KEY, _CLIENT["c"]))) == ["gpt-5"]


def test_anthropic_pages_through_the_list(monkeypatch):
    pages = {
        None: {"data": [{"id": "claude-sonnet-5-5"}], "has_more": True, "last_id": "p1"},
        "p1": {"data": [{"id": "claude-opus-5-5"}], "has_more": False},
    }

    def handler(req):
        assert req.headers["x-api-key"] == KEY
        return httpx.Response(200, json=pages[req.url.params.get("after_id")])

    mock_provider(monkeypatch, handler)
    assert ids(run(verified_models("anthropic", KEY, _CLIENT["c"]))) == ["claude-sonnet-5-5", "claude-opus-5-5"]


def test_openrouter_proves_the_key_with_an_authenticated_call(monkeypatch):
    def handler(req):
        if req.url.path.endswith("/key"):
            return httpx.Response(200 if req.headers.get("authorization") == f"Bearer {KEY}" else 401, json={})
        return httpx.Response(200, json={"data": [{"id": "anthropic/claude-sonnet-5-5"}]})

    mock_provider(monkeypatch, handler)
    assert ids(run(verified_models("openrouter", KEY, _CLIENT["c"]))) == ["anthropic/claude-sonnet-5-5"]
    with pytest.raises(ProviderError) as e:
        run(verified_models("openrouter", "sk-wrong", _CLIENT["c"]))
    assert e.value.status == 401


def test_nvidia_public_list_still_needs_a_working_key(monkeypatch):
    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "nvidia/llama-nemotron-super"}]})
        return httpx.Response(200 if req.headers["authorization"] == f"Bearer {KEY}" else 401, json={})

    mock_provider(monkeypatch, handler)
    assert ids(run(verified_models("nvidia_nim", KEY, _CLIENT["c"]))) == ["nvidia/llama-nemotron-super"]
    with pytest.raises(ProviderError) as e:
        run(verified_models("nvidia_nim", "bad", _CLIENT["c"]))
    assert e.value.status == 401


@pytest.mark.parametrize("status,expected", [(401, 401), (403, 401), (402, 402), (429, 429), (500, 502)])
def test_provider_failures_become_readable_errors_without_the_key(monkeypatch, status, expected):
    mock_provider(monkeypatch, lambda req: httpx.Response(status, text=f"bad key {KEY}"))
    with pytest.raises(ProviderError) as e:
        run(verified_models("openai", KEY, _CLIENT["c"]))
    assert e.value.status == expected and KEY not in e.value.message


def test_a_network_failure_is_reported(monkeypatch):
    def handler(req):
        raise httpx.ConnectError("boom " + KEY)

    mock_provider(monkeypatch, handler)
    with pytest.raises(ProviderError) as e:
        run(verified_models("openai", KEY, _CLIENT["c"]))
    assert e.value.status == 502 and KEY not in e.value.message


def test_no_approved_models_says_so_and_keeps_default_available(monkeypatch):
    mock_provider(monkeypatch, lambda req: httpx.Response(200, json={"data": [{"id": "whisper-1"}]}))
    with pytest.raises(ProviderError) as e:
        run(verified_models("openai", KEY, _CLIENT["c"]))
    assert e.value.status == 404 and "default" in e.value.message


@pytest.mark.parametrize("bad", ["", "   ", "has space", "x" * 600, "tab\tinside", "new\nline"])
def test_malformed_keys_are_rejected_before_any_request(monkeypatch, bad):
    def handler(req):
        raise AssertionError("no request should be made")

    mock_provider(monkeypatch, handler)
    with pytest.raises(ProviderError) as e:
        run(verified_models("openai", bad, _CLIENT["c"]))
    assert e.value.status == 422


# --- routes -------------------------------------------------------------------------------


@pytest.fixture
def client(blank_settings, monkeypatch):
    blank_settings.default_llm_model = "openrouter/nvidia/some-model:free"
    monkeypatch.setattr(main, "get_settings", lambda: blank_settings)
    with TestClient(main.app) as c:
        yield c


def test_providers_route_lists_the_fixed_providers_and_default_name(client):
    body = client.get("/api/providers").json()
    assert [p["id"] for p in body["providers"]] == ["openrouter", "nvidia_nim", "anthropic", "openai"]
    assert body["default_model"] == "nvidia/some-model:free"


def test_models_route_needs_a_key_and_a_known_provider(client):
    assert client.post("/api/models", json={"provider": "openai"}).status_code == 422
    assert client.post("/api/models", json={"provider": "evil"}, headers={"X-LLM-API-Key": KEY}).status_code == 422


def test_models_route_returns_options_and_maps_errors(client, monkeypatch):
    client.app.state.http = mock_provider(monkeypatch, lambda req: httpx.Response(200, json={"data": [{"id": "gpt-5"}]}))
    ok = client.post("/api/models", json={"provider": "openai"}, headers={"X-LLM-API-Key": KEY})
    assert ok.status_code == 200 and ok.json() == [{"id": "gpt-5", "label": "gpt-5", "recommended": True}]
    client.app.state.http = mock_provider(monkeypatch, lambda req: httpx.Response(401))
    bad = client.post("/api/models", json={"provider": "openai"}, headers={"X-LLM-API-Key": KEY})
    assert bad.status_code == 401 and KEY not in bad.text


# --- speed and reliability ----------------------------------------------------------------


def test_normalize_key_strips_outer_whitespace_and_rejects_the_rest():
    assert providers.normalize_key("  sk-abc \n") == "sk-abc"
    for bad in [None, "", "a b", "x" * 600, "a\u200bb\x00"]:
        with pytest.raises(ProviderError) as e:
            providers.normalize_key(bad)
        assert e.value.status == 422


def test_query_route_rejects_a_malformed_key_before_any_work(client):
    r = client.post("/api/query", json={"question": "cqrs", "provider": "openai", "model": "gpt-5"},
                    headers={"X-LLM-API-Key": "two words"})
    assert r.status_code == 422 and "two words" not in r.text


def test_the_app_shares_one_http_client(client):
    assert isinstance(client.app.state.http, httpx.AsyncClient)


def test_openrouter_lists_are_cached_and_the_key_is_still_checked_every_time(monkeypatch):
    def handler(req):
        if req.url.path.endswith("/key"):
            return httpx.Response(200 if req.headers.get("authorization") == f"Bearer {KEY}" else 401, json={})
        return httpx.Response(200, json={"data": [{"id": "anthropic/claude-sonnet-5-5"}]})

    c = mock_provider(monkeypatch, handler)
    run(verified_models("openrouter", KEY, c))
    run(verified_models("openrouter", KEY, c))
    paths = [r.url.path for r in CALLS]
    assert paths.count("/api/v1/models") == 1 and paths.count("/api/v1/key") == 2
    with pytest.raises(ProviderError):  # a cached list does not make a bad key pass
        run(verified_models("openrouter", "sk-wrong", c))


def test_the_cache_expires():
    now = [0.0]
    cache = providers._PublicListCache(ttl=10, clock=lambda: now[0])
    cache.put("x", ["a"])
    now[0] = 9
    assert cache.get("x") == ["a"]
    now[0] = 11
    assert cache.get("x") is None


def test_a_bad_openrouter_key_cancels_the_list_download(monkeypatch):
    async def go():
        started = asyncio.Event()
        cancelled = []

        async def handler(req):
            if req.url.path.endswith("/key"):
                await started.wait()
                return httpx.Response(401)
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return httpx.Response(200, json={"data": []})

        c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(ProviderError) as e:
            await verified_models("openrouter", KEY, c)
        return e.value.status, cancelled

    status, cancelled = run(go())
    assert status == 401 and cancelled == [True]


def test_nvidia_probes_a_small_model_and_skips_unavailable_ones(monkeypatch):
    models = ["nvidia/llama-nemotron-super-49b", "nvidia/nemotron-nano-9b", "openai/gpt-oss-20b"]
    probed = []

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": m} for m in models]})
        model = req.read().decode()
        probed.append(model)
        if "nemotron-nano" in model:
            return httpx.Response(503)  # cold or unavailable: try the next one
        return httpx.Response(200, json={})

    c = mock_provider(monkeypatch, handler)
    run(verified_models("nvidia_nim", KEY, c))
    assert "nemotron-nano" in probed[0] and len(probed) == 2
    assert "nemotron-nano" in probed[0]  # a small model goes first, not the recommended heavy one


def test_nvidia_with_no_usable_probe_says_the_key_is_unconfirmed(monkeypatch):
    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "nvidia/nemotron-nano-9b"}]})
        return httpx.Response(503)

    c = mock_provider(monkeypatch, handler)
    with pytest.raises(ProviderError) as e:
        run(verified_models("nvidia_nim", KEY, c))
    assert e.value.status == 502
