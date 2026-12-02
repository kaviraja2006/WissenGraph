import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ingest  # noqa: E402

from app.db.chroma_client import ChromaStore, ChromaStoreError  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.llm.embed import EmbeddingError  # noqa: E402
from app.models import Edge, Node  # noqa: E402


def test_plan_embeds_new_and_changed_and_removes_stale():
    existing = {"a": "h1", "b": "old", "gone": "h9"}
    wanted = {"a": "h1", "b": "new", "c": "h3"}
    assert ingest.plan_vector_changes(existing, wanted) == (["b", "c"], ["gone"])


def test_plan_does_nothing_when_unchanged():
    assert ingest.plan_vector_changes({"a": "h"}, {"a": "h"}) == ([], [])


def test_old_entries_without_a_hash_are_re_embedded():
    assert ingest.plan_vector_changes({"a": None}, {"a": "h"}) == (["a"], [])


class FakeEmbedder:
    model = "model-a"

    def __init__(self):
        self.calls = []

    async def embed_documents(self, texts, patient=False):
        self.calls.append(list(texts))
        return [[float(i), 1.0, 0.0] for i, _ in enumerate(texts)]


def tiny_kb(description="d"):
    return KnowledgeBase(
        nodes=[
            Node(id="pat-one", title="One", level=2, domain="D", summary="s", description=description),
            Node(id="pat-two", title="Two", level=2, domain="D", summary="s", description="d"),
        ],
        edges=[],
    )


def test_rerun_only_embeds_what_changed(blank_settings):
    store, embedder = ChromaStore(blank_settings), FakeEmbedder()

    assert asyncio.run(ingest.write_vectors(store, embedder, tiny_kb(), False)) == (2, 0, 0)
    assert asyncio.run(ingest.write_vectors(store, embedder, tiny_kb(), False)) == (0, 2, 0)
    assert asyncio.run(ingest.write_vectors(store, embedder, tiny_kb("changed"), False)) == (1, 1, 0)
    assert [len(c) for c in embedder.calls] == [2, 1]

    shrunk = KnowledgeBase(nodes=tiny_kb().nodes[:1], edges=[])
    assert asyncio.run(ingest.write_vectors(store, embedder, shrunk, False))[2] == 1
    collection = store.open_collection("model-a")
    assert asyncio.run(ingest.read_vector_ids(collection)) == {"pat-one"}


class FailingEmbedder(FakeEmbedder):
    async def embed_documents(self, texts, patient=False):
        raise EmbeddingError("boom")


def test_embedding_failure_leaves_the_store_untouched(blank_settings):
    store = ChromaStore(blank_settings)
    asyncio.run(ingest.write_vectors(store, FakeEmbedder(), tiny_kb(), False))

    with pytest.raises(EmbeddingError):
        asyncio.run(ingest.write_vectors(store, FailingEmbedder(), tiny_kb("changed"), False))
    # even a reset must not wipe anything when embedding fails
    with pytest.raises(EmbeddingError):
        asyncio.run(ingest.write_vectors(store, FailingEmbedder(), tiny_kb(), True))

    collection = store.open_collection("model-a")
    assert asyncio.run(ingest.read_vector_ids(collection)) == {"pat-one", "pat-two"}


def test_upserts_are_sent_in_chunks(blank_settings, monkeypatch):
    monkeypatch.setattr(ingest, "UPSERT_BATCH_SIZE", 1)
    store = ChromaStore(blank_settings)
    collection = store.open_collection("model-a")
    calls = []
    real = collection.upsert
    monkeypatch.setattr(collection, "upsert", lambda **kw: (calls.append(len(kw["ids"])), real(**kw))[1])
    monkeypatch.setattr(store, "open_collection", lambda model, reset=False: collection)

    asyncio.run(ingest.write_vectors(store, FakeEmbedder(), tiny_kb(), False))
    assert calls == [1, 1]
    assert collection.count() == 2


def test_edge_keys_match_the_delete_query_format():
    kb = KnowledgeBase(
        nodes=tiny_kb().nodes,
        edges=[Edge(source="pat-one", target="pat-two", type="DEPENDS_ON", note="n")],
    )
    assert ingest.edge_keys(kb) == ["pat-one|DEPENDS_ON|pat-two"]


def test_chroma_never_uses_its_default_embedder(blank_settings):
    collection = ChromaStore(blank_settings).open_collection("model-a")
    assert "DefaultEmbeddingFunction" not in str(collection.configuration)
    with pytest.raises(Exception):
        collection.query(query_texts=["text without a vector"], n_results=1)


def test_changing_the_embedding_model_requires_reset(blank_settings):
    store = ChromaStore(blank_settings)
    asyncio.run(ingest.write_vectors(store, FakeEmbedder(), tiny_kb(), False))

    other = FakeEmbedder()
    other.model = "model-b"
    with pytest.raises(ChromaStoreError, match="--reset"):
        asyncio.run(ingest.write_vectors(store, other, tiny_kb(), False))

    assert asyncio.run(ingest.write_vectors(store, other, tiny_kb(), True)) == (2, 0, 0)


def test_stored_vectors_use_cosine_distance(blank_settings):
    store = ChromaStore(blank_settings)
    asyncio.run(ingest.write_vectors(store, FakeEmbedder(), tiny_kb(), False))
    collection = store.open_collection("model-a")
    config = collection.configuration
    assert "cosine" in str(config)


def test_dry_run_needs_no_credentials(blank_settings, capsys):
    args = SimpleNamespace(kb=ingest.DEFAULT_KB_PATH, reset=False, dry_run=True)
    assert asyncio.run(ingest.run(args)) == 0
    assert "Validation passed" in capsys.readouterr().out


# --- embedding cache -------------------------------------------------------------


def cache_for(kb, model="model-a", skip=()):
    """A cache file's contents for `kb`, with vectors that are recognisably not the fake embedder's."""
    from app.kb import embedding_text

    return {
        n.id: (ingest.text_hash(embedding_text(n)), [9.0, 9.0, 9.0]) for n in kb.nodes if n.id not in skip
    }


def write_cache(path, kb, model="model-a", skip=()):
    ingest.save_embedding_cache(path, model, cache_for(kb, model, skip))


def test_cache_round_trip_is_readable_and_model_scoped(tmp_path):
    path = tmp_path / "cache.json"
    entries = {"pat-one": ("h1", [0.123456789012, 1.0]), "pat-two": ("h2", [0.5, -0.25])}
    assert ingest.save_embedding_cache(path, "model-a", entries) is True
    assert ingest.save_embedding_cache(path, "model-a", entries) is False  # unchanged: file not rewritten
    assert path.read_text(encoding="utf-8").count("\n") == 4  # one node per line
    loaded = ingest.load_embedding_cache(path, "model-a")
    assert loaded["pat-one"] == ("h1", [0.12345679, 1.0])
    assert ingest.load_embedding_cache(path, "model-b") == {}  # another model: cache ignored
    assert ingest.load_embedding_cache(tmp_path / "missing.json", "model-a") == {}
    path.write_text("{not json", encoding="utf-8")
    assert ingest.load_embedding_cache(path, "model-a") == {}  # damaged: ignored, not fatal


def test_cache_hit_skips_the_embedding_api(blank_settings, tmp_path):
    path = tmp_path / "cache.json"
    write_cache(path, tiny_kb())
    store, embedder = ChromaStore(blank_settings), FakeEmbedder()

    assert asyncio.run(ingest.write_vectors(store, embedder, tiny_kb(), False, path)) == (2, 0, 0)
    assert embedder.calls == []  # nothing was embedded
    stored = store.open_collection("model-a").get(include=["embeddings"])
    assert all(list(v) == [9.0, 9.0, 9.0] for v in stored["embeddings"])  # the cached vectors


def test_stale_hash_and_other_model_are_ignored_and_only_stale_nodes_are_embedded(blank_settings, tmp_path):
    path = tmp_path / "cache.json"
    write_cache(path, tiny_kb())  # cached from the "d" text
    store, embedder = ChromaStore(blank_settings), FakeEmbedder()

    # pat-one's text changed since the cache was made: only it is embedded; pat-two uses the cache
    assert asyncio.run(ingest.write_vectors(store, embedder, tiny_kb("changed"), False, path)) == (2, 0, 0)
    assert [len(c) for c in embedder.calls] == [1]
    got = store.open_collection("model-a").get(include=["embeddings"])
    vectors = {i: list(v) for i, v in zip(got["ids"], got["embeddings"])}
    assert vectors["pat-two"] == [9.0, 9.0, 9.0] and vectors["pat-one"] != [9.0, 9.0, 9.0]

    # a cache made with another model is not used at all
    other = FakeEmbedder()
    write_cache(path, tiny_kb(), model="model-z")
    store2 = ChromaStore(blank_settings.model_copy(update={"chroma_path": tmp_path / "second"}))
    assert asyncio.run(ingest.write_vectors(store2, other, tiny_kb(), False, path)) == (2, 0, 0)
    assert [len(c) for c in other.calls] == [2]


def test_vectors_keep_the_original_order_when_cache_and_api_are_mixed(blank_settings, tmp_path):
    path = tmp_path / "cache.json"
    write_cache(path, tiny_kb(), skip={"pat-one"})  # only pat-two is cached
    plan = asyncio.run(
        ingest.prepare_vectors(ChromaStore(blank_settings), FakeEmbedder(), tiny_kb(), False, path)
    )
    assert plan.to_embed == ["pat-one", "pat-two"]
    assert plan.vectors == [[0.0, 1.0, 0.0], [9.0, 9.0, 9.0]]  # API vector first, cached second
    assert plan.from_cache == 1


def test_cache_only_fails_when_a_node_is_missing_and_never_calls_the_api(blank_settings, tmp_path):
    path = tmp_path / "cache.json"
    write_cache(path, tiny_kb(), skip={"pat-two"})
    store, embedder = ChromaStore(blank_settings), FailingEmbedder()

    with pytest.raises(ingest.CacheMissError, match="pat-two"):
        asyncio.run(ingest.write_vectors(store, embedder, tiny_kb(), False, path, cache_only=True))
    assert embedder.calls == []
    assert store.open_collection("model-a").count() == 0  # nothing was written

    write_cache(path, tiny_kb())  # complete cache: the same call now succeeds, still with no API call
    assert asyncio.run(ingest.write_vectors(store, FailingEmbedder(), tiny_kb(), False, path, True)) == (2, 0, 0)


def test_default_arguments_never_read_the_real_cache(blank_settings, monkeypatch, tmp_path):
    bad = tmp_path / "real.json"
    write_cache(bad, tiny_kb())
    monkeypatch.setattr(ingest, "DEFAULT_CACHE_PATH", bad)
    embedder = FakeEmbedder()
    asyncio.run(ingest.write_vectors(ChromaStore(blank_settings), embedder, tiny_kb(), False))
    assert [len(c) for c in embedder.calls] == [2]  # cache_path=None: no cache


def test_export_from_chroma_writes_only_current_vectors_with_no_api_call(blank_settings, tmp_path):
    store, embedder = ChromaStore(blank_settings), FakeEmbedder()
    asyncio.run(ingest.write_vectors(store, embedder, tiny_kb(), False))
    path = tmp_path / "cache.json"

    exported, missing, changed = asyncio.run(ingest.export_cache(store, "model-a", tiny_kb(), path))
    assert (exported, missing, changed) == (2, [], True)
    assert len(embedder.calls) == 1  # only the original embedding; the export made none
    from app.kb import embedding_text

    cached = ingest.load_embedding_cache(path, "model-a")
    assert cached["pat-one"][0] == ingest.text_hash(embedding_text(tiny_kb().nodes[0]))

    # pat-one's text has changed since it was stored: its old vector must not be exported
    path.unlink()
    exported, missing, _ = asyncio.run(ingest.export_cache(store, "model-a", tiny_kb("changed"), path))
    assert (exported, missing) == (1, ["pat-one"])

    # the file export_cache really produced (not a hand-made one) rebuilds a fresh store without the API
    assert asyncio.run(ingest.export_cache(store, "model-a", tiny_kb(), path))[:2] == (2, [])
    fresh = ChromaStore(blank_settings.model_copy(update={"chroma_path": tmp_path / "fresh"}))
    assert asyncio.run(ingest.write_vectors(fresh, FailingEmbedder(), tiny_kb(), False, path, True)) == (2, 0, 0)
    original = store.open_collection("model-a").get(include=["embeddings"])
    rebuilt = fresh.open_collection("model-a").get(include=["embeddings"])
    by_id = lambda g: {i: [round(float(x), 6) for x in v] for i, v in zip(g["ids"], g["embeddings"])}  # noqa: E731
    assert by_id(rebuilt) == by_id(original)
