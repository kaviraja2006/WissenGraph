"""Embeddings through the Google Gen AI SDK (the server's own key, never a user's)."""

import asyncio
import logging
import random
from typing import Any

from google import genai
from google.genai import errors, types

from app.config import Settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4


class EmbeddingError(RuntimeError):
    """A readable failure. The message never contains the API key."""


class Embedder:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._model = settings.embedding_model
        self._key = settings.embedding_api_key
        self._batch_size = settings.embedding_batch_size
        self._timeout_ms = int(settings.embedding_timeout_seconds * 1000)
        self._client = client  # tests pass a fake

    @property
    def is_configured(self) -> bool:
        return bool(self._model and self._key and self._key.get_secret_value())

    @property
    def model(self) -> str:
        if not self._model:
            raise EmbeddingError("EMBEDDING_MODEL is missing from .env")
        return self._model

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.is_configured:
                raise EmbeddingError(
                    "Set EMBEDDING_MODEL and EMBEDDING_API_KEY in .env"
                )
            self._client = genai.Client(
                api_key=self._key.get_secret_value(),
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._client

    async def aclose(self) -> None:
        """Close the HTTP session. Safe to call more than once or before first use."""
        client, self._client = self._client, None
        aio = getattr(client, "aio", None)
        if aio is not None and hasattr(aio, "aclose"):
            await aio.aclose()

    async def embed_query(self, text: str) -> list[float]:
        # No task_type: measured on gemini-embedding-2, the vectors are identical
        # (cosine 1.0) with RETRIEVAL_QUERY, RETRIEVAL_DOCUMENT or no task type.
        return (await self.embed_documents([text]))[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches, keeping the input order."""
        if not texts:
            return []
        if any(not t.strip() for t in texts):
            raise EmbeddingError("Cannot embed empty text")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        client = self._get_client()
        # gemini-embedding-2 is multimodal: a plain list of strings is merged into ONE
        # embedding. Wrapping each text in its own Content returns one vector per text.
        contents = [types.Content(parts=[types.Part(text=text)]) for text in batch]
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                result = await client.aio.models.embed_content(
                    model=self.model, contents=contents
                )
            except errors.APIError as exc:
                if exc.code in RETRYABLE_STATUS and attempt < MAX_ATTEMPTS:
                    delay = _backoff(attempt)
                    logger.warning(
                        "Embedding request returned %s; retry %d/%d in %.1fs",
                        exc.code, attempt, MAX_ATTEMPTS - 1, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise EmbeddingError(_describe(exc.code)) from None
            except (TimeoutError, OSError) as exc:
                if attempt < MAX_ATTEMPTS:
                    delay = _backoff(attempt)
                    logger.warning(
                        "Embedding request failed (%s); retry %d/%d in %.1fs",
                        type(exc).__name__, attempt, MAX_ATTEMPTS - 1, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise EmbeddingError(
                    f"Could not reach the embedding service ({type(exc).__name__})"
                ) from None
            return _vectors(result, expected=len(batch))
        raise EmbeddingError("Embedding failed")  # pragma: no cover


def _backoff(attempt: int) -> float:
    """1s, 2s, 4s ... with jitter, so concurrent callers do not retry in lockstep."""
    return 2 ** (attempt - 1) * (0.5 + random.random())


def _vectors(result: Any, expected: int) -> list[list[float]]:
    embeddings = getattr(result, "embeddings", None) or []
    vectors = [list(e.values) for e in embeddings if getattr(e, "values", None)]
    if len(vectors) != expected:
        raise EmbeddingError(
            f"Embedding service returned {len(vectors)} vectors for {expected} texts"
        )
    return vectors


def _describe(code: int | None) -> str:
    if code in (401, 403):
        return "The embedding API key was rejected: check EMBEDDING_API_KEY"
    if code == 404:
        return "Embedding model not found: check EMBEDDING_MODEL"
    if code == 429:
        return "Embedding rate limit reached: try again shortly"
    return f"Embedding service error (HTTP {code})"
