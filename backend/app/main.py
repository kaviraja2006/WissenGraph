"""FastAPI application."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.db.chroma_client import ChromaStore
from app.db.neo4j_client import Neo4jClient
from app.kb import KnowledgeBaseError, load_knowledge_base
from app.limits import LimitExceeded, UsageLimiter
from app.llm.embed import Embedder
from app.llm.generate import LLMTarget
from app.models import HealthResponse, QueryRequest
from app.pipeline import Deps, run_query
from app.retrieval import router
from app.retrieval.keyword import KnowledgeIndex
from app.sse import sse_stream

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.neo4j = Neo4jClient(settings)
    app.state.chroma = ChromaStore(settings)
    app.state.embedder = Embedder(settings)
    # Keyword index from the same file that was ingested. Restart after re-ingesting.
    try:
        app.state.index = KnowledgeIndex(load_knowledge_base())
    except KnowledgeBaseError:
        logger.warning("Keyword index not built: knowledge base unreadable", exc_info=True)
        app.state.index = None
    app.state.deps = (
        Deps(settings, app.state.index, app.state.embedder, app.state.chroma, app.state.neo4j)
        if app.state.index is not None
        else None
    )
    app.state.limiter = UsageLimiter(settings.rate_limit_per_minute, settings.daily_request_limit)
    warmup = asyncio.create_task(_warm_up(app, settings))
    try:
        yield
    finally:
        warmup.cancel()
        await asyncio.gather(warmup, return_exceptions=True)
        await app.state.neo4j.close()
        await app.state.embedder.aclose()


async def _warm_up(app: FastAPI, settings) -> None:
    """Pay the first-request costs (AuraDB connection and TLS, Chroma index load, embedding
    client) at startup instead of on the first question. Never fails startup."""

    async def open_chroma() -> None:
        if settings.embedding_model:
            await asyncio.to_thread(app.state.chroma._search_collection, settings.embedding_model)

    async def open_embedder() -> None:
        if app.state.embedder.is_configured:
            app.state.embedder._get_client()

    results = await asyncio.gather(
        app.state.neo4j.health(), open_chroma(), open_embedder(), return_exceptions=True
    )
    for result in results:
        if isinstance(result, Exception):
            logger.warning("Warm-up step failed (%s)", type(result).__name__)


app = FastAPI(title="WissenGraph API", version="0.1.0", lifespan=lifespan)


@app.get("/api/health", response_model=HealthResponse)
async def health(request: Request, response: Response) -> HealthResponse:
    neo4j, chroma = await asyncio.gather(
        request.app.state.neo4j.health(),
        request.app.state.chroma.health(),
    )
    healthy = neo4j.status == "ok" and chroma.status == "ok"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if healthy else "degraded", neo4j=neo4j, chromadb=chroma
    )


@app.post("/api/query")
async def query(
    body: QueryRequest,
    request: Request,
    x_llm_api_key: str | None = Header(default=None),
) -> StreamingResponse:
    """Streams `retrieval`, then `token` events, then `final` (or `error`) as SSE."""
    state = request.app.state
    settings = state.deps.settings if state.deps else get_settings()

    if state.deps is None:
        raise HTTPException(503, "The knowledge base could not be loaded on the server.")
    if len(body.question) > settings.max_question_chars:
        raise HTTPException(
            422, f"The question is too long (limit {settings.max_question_chars} characters)."
        )
    if x_llm_api_key:
        raise HTTPException(501, "Using your own API key is not available yet.")
    if body.provider or body.model:
        raise HTTPException(
            422, "provider and model can only be sent together with your own API key."
        )

    # Greetings and the like make no API call, so they are not counted.
    if router.check_rules(body.question) is None:
        client_id = request.client.host if request.client else "unknown"
        try:
            state.limiter.acquire(client_id, uses_default_key=True)
        except LimitExceeded as exc:
            raise HTTPException(
                429, exc.message, headers={"Retry-After": str(exc.retry_after)}
            ) from None

    target = None
    if settings.default_llm_model and settings.default_llm_api_key:
        target = LLMTarget(
            model=settings.default_llm_model,
            api_key=settings.default_llm_api_key.get_secret_value(),
            source="default",
        )

    events = run_query(body.question, body.max_hops, state.deps, target)
    return StreamingResponse(
        sse_stream(events, settings.sse_keepalive_seconds),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
