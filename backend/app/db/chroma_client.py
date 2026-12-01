"""Local ChromaDB store. Its calls are synchronous, so they run in a worker thread."""

import asyncio
import logging
import threading

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from app.config import Settings
from app.models import ComponentHealth

logger = logging.getLogger(__name__)

COLLECTION_NAME = "concepts"


class ChromaStoreError(RuntimeError):
    """The vector store cannot be used as configured."""


class ChromaStore:
    def __init__(self, settings: Settings) -> None:
        self._path = settings.chroma_path
        self._client: ClientAPI | None = None
        self._client_lock = threading.Lock()

    @property
    def client(self) -> ClientAPI:
        """Create the client once, even if several worker threads ask at the same time."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = chromadb.PersistentClient(
                        path=str(self._path),
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
        return self._client

    def open_collection(self, embedding_model: str, reset: bool = False) -> Collection:
        """Open the concept collection (cosine distance), creating it if needed.

        Vectors from different embedding models cannot be compared, so a collection
        built with another model is refused unless `reset` drops it first.
        """
        if reset:
            try:
                self.client.delete_collection(COLLECTION_NAME)
            except Exception:  # nothing to delete
                logger.debug("No existing collection to reset", exc_info=True)
        # embedding_function=None: vectors always come from our embedder. Without it,
        # Chroma attaches a local ONNX model and would silently use it for any query
        # that passes text instead of a vector.
        collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": embedding_model},
            embedding_function=None,
        )
        stored = (collection.metadata or {}).get("embedding_model")
        if stored != embedding_model:
            raise ChromaStoreError(
                f"The collection was built with embedding model '{stored}', but "
                f"EMBEDDING_MODEL is '{embedding_model}'. Re-run ingestion with --reset."
            )
        return collection

    async def health(self) -> ComponentHealth:
        try:
            await asyncio.to_thread(lambda: self.client.heartbeat())
        except Exception as exc:  # the health route must report, not crash
            detail = f"ChromaDB check failed ({type(exc).__name__})"
            logger.warning(detail, exc_info=True)
            return ComponentHealth(status="error", detail=detail)
        return ComponentHealth(status="ok")
