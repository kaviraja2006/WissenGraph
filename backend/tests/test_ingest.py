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
