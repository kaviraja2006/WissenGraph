"""Embeddings: a local ONNX model (EMBEDDING_MODEL=local/<name>, no key, no network after the
first download) or the Google Gen AI SDK (the server's own key, never a user's)."""

import asyncio
import re
import logging
import random
from typing import Any

from google import genai
from google.genai import errors, types

from app.config import Settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4
# Ingestion is a one-off that can wait out a per-minute quota; a user's question cannot.
PATIENT_ATTEMPTS = 7
PATIENT_RATE_LIMIT_DELAYS = (5, 10, 20, 40, 60, 60)  # seconds before retry 1, 2, ...


LOCAL_PREFIX = "local/"


class EmbeddingError(RuntimeError):
    """A readable failure. The message never contains the API key."""


class Embedder:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._model = settings.embedding_model
        self._key = settings.embedding_api_key
        self._batch_size = settings.embedding_batch_size
        self._timeout_ms = int(settings.embedding_timeout_seconds * 1000)
        self._client = client  # tests pass a fake
        self._local: Any | None = None

    @property
    def is_local(self) -> bool:
        return bool(self._model and self._model.startswith(LOCAL_PREFIX))

    @property
    def is_configured(self) -> bool:
        if self.is_local:
            return True
        return bool(self._model and self._key and self._key.get_secret_value())

    def _get_local_model(self) -> Any:
        if self._local is None:
            try:
                from fastembed import TextEmbedding
            except ImportError:
                raise EmbeddingError("Local embeddings need `pip install fastembed`") from None
            try:
                self._local = TextEmbedding(self.model.removeprefix(LOCAL_PREFIX))
            except Exception as exc:  # unknown model name, failed download
                raise EmbeddingError(f"Could not load the local embedding model ({type(exc).__name__})") from None
        return self._local

    def _embed_local(self, texts: list[str], query: bool) -> list[list[float]]:
        model = self._get_local_model()
        # BGE models are trained to embed a search query differently from a passage.
        run = model.query_embed if query else model.embed
        return [[float(x) for x in v] for v in run(texts)]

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
        if not text.strip():
            raise EmbeddingError("Cannot embed empty text")
        if self.is_local:
            return (await asyncio.to_thread(self._embed_local, [text], True))[0]
        # No task_type: measured on gemini-embedding-2, the vectors are identical
        # (cosine 1.0) with RETRIEVAL_QUERY, RETRIEVAL_DOCUMENT or no task type.
        return (await self.embed_documents([text]))[0]

    async def embed_documents(self, texts: list[str], patient: bool = False) -> list[list[float]]:
        """Embed texts in batches, keeping the input order. `patient` waits much longer on a
        rate limit (for ingestion); the default fails within a few seconds (for live queries)."""
        if not texts:
            return []
        if any(not t.strip() for t in texts):
            raise EmbeddingError("Cannot embed empty text")

        if self.is_local:
            return await asyncio.to_thread(self._embed_local, texts, False)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch, patient))
        return vectors

    async def _embed_batch(self, batch: list[str], patient: bool = False) -> list[list[float]]:
        client = self._get_client()
        # gemini-embedding-2 is multimodal: a plain list of strings is merged into ONE
        # embedding. Wrapping each text in its own Content returns one vector per text.
        contents = [types.Content(parts=[types.Part(text=text)]) for text in batch]
        attempts = PATIENT_ATTEMPTS if patient else MAX_ATTEMPTS
        for attempt in range(1, attempts + 1):
            try:
                result = await client.aio.models.embed_content(
                    model=self.model, contents=contents
                )
            except errors.APIError as exc:
                if exc.code == 429 and (daily := daily_quota_message(exc)):
                    raise EmbeddingError(daily) from None  # no point waiting out a daily limit
                if exc.code in RETRYABLE_STATUS and attempt < attempts:
                    delay = (
                        PATIENT_RATE_LIMIT_DELAYS[min(attempt, len(PATIENT_RATE_LIMIT_DELAYS)) - 1]
                        if patient and exc.code == 429
                        else _backoff(attempt)
                    )
                    logger.warning(
                        "Embedding request returned %s; retry %d/%d in %.1fs",
                        exc.code, attempt, attempts - 1, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise EmbeddingError(_describe(exc.code, patient)) from None
            except (TimeoutError, OSError) as exc:
                if attempt < attempts:
                    delay = _backoff(attempt)
                    logger.warning(
                        "Embedding request failed (%s); retry %d/%d in %.1fs",
                        type(exc).__name__, attempt, attempts - 1, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise EmbeddingError(
                    f"Could not reach the embedding service ({type(exc).__name__})"
                ) from None
            return _vectors(result, expected=len(batch))
        raise EmbeddingError("Embedding failed")  # pragma: no cover


_PER_DAY = re.compile(r"per\s*day|PerDay", re.IGNORECASE)
_RETRY_IN = re.compile(r"retry in\s+((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", re.IGNORECASE)


def daily_quota_message(exc: Exception) -> str | None:
    """If a 429 is the per-day quota, waiting a few seconds cannot help: say so, with the
    provider's own reset time when it gives one. Only the quota text is read, never the key."""
    text = str(exc)
    if not _PER_DAY.search(text):
        return None
    when = _RETRY_IN.search(text)
    reset = ""
    if when and when.group(1):
        parts = re.findall(r"(\d+)([hm])", when.group(1))
        reset = " (resets in about " + " ".join(f"{n}{u}" for n, u in parts) + ")" if parts else ""
    return f"The embedding API's daily quota is used up{reset}. Try again later, or use a key with a higher limit"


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


def _describe(code: int | None, patient: bool = False) -> str:
    if code in (401, 403):
        return "The embedding API key was rejected: check EMBEDDING_API_KEY"
    if code == 404:
        return "Embedding model not found: check EMBEDDING_MODEL"
    if code == 429:
        if patient:
            return (
                "Embedding rate limit still reached after waiting. Try again in a few minutes; "
                "if it keeps happening, your embedding quota for the day may be used up"
            )
        return "Embedding rate limit reached: try again shortly"
    return f"Embedding service error (HTTP {code})"
