import asyncio
from types import SimpleNamespace

import pytest
from google.genai import errors, types
from pydantic import SecretStr

from app.llm import embed as embed_module
from app.llm.embed import Embedder, EmbeddingError


class FakeModels:
    def __init__(self, script):
        self.script = list(script)  # each item: an exception to raise or None
        self.calls: list[list[str]] = []

    async def embed_content(self, model, contents):
        # Each text must arrive as its own Content, as the real API requires for
        # one vector per text.
        assert all(isinstance(c, types.Content) for c in contents)
        texts = [c.parts[0].text for c in contents]
        self.calls.append(texts)
        step = self.script.pop(0) if self.script else None
        if step is not None:
            raise step
        # one distinct vector per text so order can be checked
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(len(t)), 1.0]) for t in texts]
        )


def make(settings, script=(), batch=50):
    settings = settings.model_copy(
        update={
            "embedding_model": "gemini-embedding-2",
            "embedding_api_key": SecretStr("test-key-123"),
            "embedding_batch_size": batch,
        }
    )
    models = FakeModels(script)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return Embedder(settings, client=client), models


def api_error(code):
    return errors.APIError(code, {"error": {"message": "boom test-key-123"}})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None

    monkeypatch.setattr(embed_module.asyncio, "sleep", instant)


def test_batches_and_keeps_order(blank_settings):
    embedder, models = make(blank_settings, batch=2)
    vectors = asyncio.run(embedder.embed_documents(["a", "bb", "ccc", "dddd", "e"]))

    assert [len(c) for c in models.calls] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 1.0]


def test_query_returns_one_vector(blank_settings):
    embedder, _ = make(blank_settings)
    assert asyncio.run(embedder.embed_query("hello")) == [5.0, 1.0]


def test_retries_rate_limit_then_succeeds(blank_settings):
    embedder, models = make(blank_settings, script=[api_error(429), api_error(503)])
    asyncio.run(embedder.embed_documents(["a"]))
    assert len(models.calls) == 3


def test_gives_up_after_repeated_failures(blank_settings):
    embedder, models = make(blank_settings, script=[api_error(429)] * 4)
    with pytest.raises(EmbeddingError, match="rate limit"):
        asyncio.run(embedder.embed_documents(["a"]))
    assert len(models.calls) == 4


def test_bad_key_fails_fast_without_leaking_it(blank_settings):
    embedder, models = make(blank_settings, script=[api_error(403)])
    with pytest.raises(EmbeddingError) as info:
        asyncio.run(embedder.embed_documents(["a"]))
    assert len(models.calls) == 1
    assert "test-key-123" not in str(info.value)


def test_empty_text_is_rejected_and_empty_list_is_free(blank_settings):
    embedder, models = make(blank_settings)
    assert asyncio.run(embedder.embed_documents([])) == []
    with pytest.raises(EmbeddingError):
        asyncio.run(embedder.embed_documents(["ok", "   "]))
    assert models.calls == []


def test_timeouts_are_retried_with_logging(blank_settings, caplog):
    embedder, models = make(blank_settings, script=[TimeoutError(), OSError()])
    with caplog.at_level("WARNING"):
        asyncio.run(embedder.embed_documents(["a"]))
    assert len(models.calls) == 3
    assert sum("retry" in r.message for r in caplog.records) == 2


def test_aclose_closes_the_session_once_and_is_safe_to_repeat(blank_settings):
    closed = []

    async def aclose():
        closed.append(1)

    embedder, _ = make(blank_settings)
    embedder._client.aio.aclose = aclose
    asyncio.run(embedder.aclose())
    asyncio.run(embedder.aclose())
    assert closed == [1]
    assert asyncio.run(Embedder(blank_settings).aclose()) is None


def test_missing_configuration_gives_a_clear_message(blank_settings):
    embedder = Embedder(blank_settings)
    assert not embedder.is_configured
    with pytest.raises(EmbeddingError, match="EMBEDDING_API_KEY"):
        asyncio.run(embedder.embed_query("hello"))


def test_live_queries_give_up_quickly_on_a_rate_limit(blank_settings, monkeypatch):
    sleeps = []

    async def record(d):
        sleeps.append(d)

    monkeypatch.setattr(embed_module.asyncio, "sleep", record)
    embedder, models = make(blank_settings, script=[api_error(429)] * 10)
    with pytest.raises(EmbeddingError, match="try again shortly"):
        asyncio.run(embedder.embed_query("q"))
    assert len(models.calls) == embed_module.MAX_ATTEMPTS
    assert sum(sleeps) < 20  # a user is not left waiting


def test_ingestion_waits_out_a_rate_limit_with_long_pauses(blank_settings, monkeypatch):
    sleeps = []

    async def record(d):
        sleeps.append(d)

    monkeypatch.setattr(embed_module.asyncio, "sleep", record)
    embedder, models = make(blank_settings, script=[api_error(429)] * 3)  # then succeeds
    assert asyncio.run(embedder.embed_documents(["a"], patient=True)) == [[1.0, 1.0]]
    assert sleeps == [5, 10, 20] and len(models.calls) == 4


def test_ingestion_reports_a_possible_daily_quota_when_waiting_does_not_help(blank_settings, monkeypatch):
    async def instant(_):
        return None

    monkeypatch.setattr(embed_module.asyncio, "sleep", instant)
    embedder, models = make(blank_settings, script=[api_error(429)] * 20)
    with pytest.raises(EmbeddingError, match="quota for the day"):
        asyncio.run(embedder.embed_documents(["a"], patient=True))
    assert len(models.calls) == embed_module.PATIENT_ATTEMPTS


DAILY = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: embed_content_free_tier_requests, limit: 1000, "
    "description: Embed content requests per day limit exceeded on Free Tier.\nPlease retry in 9h8m13.38s."
)


def test_a_daily_quota_fails_at_once_with_the_reset_time_and_never_the_key(blank_settings, monkeypatch):
    sleeps = []

    async def record(d):
        sleeps.append(d)

    monkeypatch.setattr(embed_module.asyncio, "sleep", record)
    err = errors.APIError(429, {"error": {"message": DAILY + " key=test-key-123"}})
    for patient in (False, True):
        embedder, models = make(blank_settings, script=[err] * 5)
        with pytest.raises(EmbeddingError) as e:
            asyncio.run(embedder.embed_documents(["a"], patient=patient))
        assert "daily quota is used up (resets in about 9h 8m)" in str(e.value)
        assert "test-key-123" not in str(e.value)
        assert len(models.calls) == 1 and sleeps == []  # no retries, no waiting


def test_a_per_minute_429_is_still_retried(blank_settings):
    embedder, models = make(blank_settings, script=[api_error(429)])
    assert asyncio.run(embedder.embed_query("x")) == [1.0, 1.0]
    assert len(models.calls) == 2


# --- local embeddings -------------------------------------------------------------------


class FakeLocalModel:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(("doc", list(texts)))
        return ([float(len(t)), 0.0] for t in texts)

    def query_embed(self, texts):
        self.calls.append(("query", list(texts)))
        return ([float(len(t)), 1.0] for t in texts)


def make_local(settings):
    settings = settings.model_copy(update={"embedding_model": "local/BAAI/bge-small-en-v1.5", "embedding_api_key": None})
    embedder = Embedder(settings)
    embedder._local = FakeLocalModel()
    return embedder


def test_local_model_needs_no_api_key(blank_settings):
    embedder = make_local(blank_settings)
    assert embedder.is_local and embedder.is_configured


def test_local_documents_and_queries_use_the_right_method(blank_settings):
    embedder = make_local(blank_settings)
    docs = asyncio.run(embedder.embed_documents(["a", "bb"]))
    query = asyncio.run(embedder.embed_query("ccc"))
    assert docs == [[1.0, 0.0], [2.0, 0.0]]
    assert query == [3.0, 1.0]
    assert [c[0] for c in embedder._local.calls] == ["doc", "query"]


def test_local_rejects_empty_text(blank_settings):
    embedder = make_local(blank_settings)
    with pytest.raises(EmbeddingError):
        asyncio.run(embedder.embed_query("  "))
