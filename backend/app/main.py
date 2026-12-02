"""FastAPI application."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import ROOT_DIR, get_settings
from app.db.chroma_client import ChromaStore
from app.db.neo4j_client import Neo4jClient, keep_alive_loop
from app.kb import KnowledgeBaseError, load_knowledge_base
from app.limits import LimitExceeded, UsageLimiter
from app.llm.embed import Embedder
from app.llm.generate import LLMTarget
from app.llm.providers import (
    PROVIDERS,
    ProviderError,
    is_approved,
    make_client,
    normalize_key,
    target_model,
    verified_models,
)
from app.models import (
    HealthResponse,
    ModelListRequest,
    ModelOption,
    NodeDetail,
    ProviderOut,
    ProvidersResponse,
    QueryRequest,
)
from app.pipeline import Deps, run_query
from app.retrieval import router
from app.retrieval.keyword import KnowledgeIndex
from app.sse import sse_stream

logger = logging.getLogger(__name__)

BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark_results.json"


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
    app.state.http = make_client()  # shared by /api/models so provider connections are reused
    app.state.limiter = UsageLimiter(settings.rate_limit_per_minute, settings.daily_request_limit)
    warmup = asyncio.create_task(_warm_up(app, settings))
    background = [warmup]
    if settings.enable_neo4j_keepalive and app.state.neo4j.is_configured:
        interval = max(60.0, settings.neo4j_keepalive_hours * 3600)  # never hammer the database
        background.append(asyncio.create_task(keep_alive_loop(app.state.neo4j, interval)))
    try:
        yield
    finally:
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        await app.state.neo4j.close()
        await app.state.embedder.aclose()
        await app.state.http.aclose()


async def _warm_up(app: FastAPI, settings) -> None:
    """Pay the first-request costs (AuraDB connection and TLS, Chroma index load, embedding
    client) at startup instead of on the first question. Never fails startup."""

    async def open_chroma() -> None:
        if settings.embedding_model:
            await asyncio.to_thread(app.state.chroma._search_collection, settings.embedding_model)

    async def open_embedder() -> None:
        if app.state.embedder.is_local:
            await asyncio.to_thread(app.state.embedder._get_local_model)  # load the model now
        elif app.state.embedder.is_configured:
            app.state.embedder._get_client()

    results = await asyncio.gather(
        app.state.neo4j.health(), open_chroma(), open_embedder(), return_exceptions=True
    )
    for result in results:
        if isinstance(result, Exception):
            logger.warning("Warm-up step failed (%s)", type(result).__name__)


app = FastAPI(title="WissenGraph API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-LLM-API-Key"],  # the key travels in a header, never a cookie
    expose_headers=["Retry-After"],
    allow_credentials=False,
)


@app.api_route("/api/ping", methods=["GET", "HEAD"], include_in_schema=False)
async def ping() -> dict[str, str]:
    """Liveness only: no database, vector store or embedding call, and not counted by the usage
    limiter. Point uptime monitors, the Render health check and the keep-awake pinger here;
    /api/health runs live AuraDB and ChromaDB checks and is for people, not for a 10-minute timer."""
    return {"status": "ok"}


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


def _settings(request: Request):
    """The same settings the query route uses: the loaded deps' copy when there is one."""
    deps = request.app.state.deps
    return deps.settings if deps else get_settings()


def _acquire(request: Request, uses_default_key: bool) -> None:
    client_id = request.client.host if request.client else "unknown"
    try:
        request.app.state.limiter.acquire(client_id, uses_default_key=uses_default_key)
    except LimitExceeded as exc:
        raise HTTPException(
            429, exc.message, headers={"Retry-After": str(exc.retry_after)}
        ) from None


@app.get("/api/providers", response_model=ProvidersResponse)
async def providers(request: Request) -> ProvidersResponse:
    model = _settings(request).default_llm_model
    return ProvidersResponse(
        providers=[ProviderOut(id=p.id, label=p.label, key_hint=p.key_hint) for p in PROVIDERS.values()],
        # "openrouter/vendor/model" -> "vendor/model"
        default_model=model.split("/", 1)[1] if model and "/" in model else model,
    )


@app.get("/api/nodes/{node_id}", response_model=NodeDetail)
async def node_detail(node_id: str, request: Request) -> NodeDetail:
    """A node's definition with its incoming and outgoing edges, from the loaded knowledge base."""
    index = request.app.state.index
    if index is None:
        raise HTTPException(503, "The knowledge base could not be loaded on the server.")
    node = index.nodes.get(node_id)
    if node is None:
        raise HTTPException(404, "No concept with that id.")
    return NodeDetail(
        node=node,
        outgoing=index.outgoing.get(node_id, []),
        incoming=index.incoming.get(node_id, []),
    )


@app.get("/api/benchmark")
async def benchmark() -> dict:
    """The last results written by `python backend/eval.py`."""
    try:
        return await asyncio.to_thread(lambda: json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise HTTPException(
            404, "No benchmark results yet. Run `python backend/eval.py` to create them."
        ) from None
    except (OSError, ValueError):
        logger.warning("Benchmark results unreadable", exc_info=True)
        raise HTTPException(500, "The benchmark results file could not be read.") from None


@app.post("/api/models", response_model=list[ModelOption])
async def models(
    body: ModelListRequest,
    request: Request,
    x_llm_api_key: str | None = Header(default=None),
) -> list[ModelOption]:
    """Check a user's key with their provider and return the approved models it can use."""
    if not (x_llm_api_key or "").strip():
        raise HTTPException(422, "Enter an API key first.")
    _acquire(request, uses_default_key=False)  # each call reaches out to a provider
    try:
        return await verified_models(body.provider, x_llm_api_key, request.app.state.http)
    except ProviderError as exc:
        raise HTTPException(exc.status, exc.message) from None


@app.post("/api/query")
async def query(
    body: QueryRequest,
    request: Request,
    x_llm_api_key: str | None = Header(default=None),
) -> StreamingResponse:
    """Streams `retrieval`, then `token` events, then `final` (or `error`) as SSE."""
    state = request.app.state
    settings = _settings(request)

    if state.deps is None:
        raise HTTPException(503, "The knowledge base could not be loaded on the server.")
    if len(body.question) > settings.max_question_chars:
        raise HTTPException(
            422, f"The question is too long (limit {settings.max_question_chars} characters)."
        )
    user_key = None
    if (x_llm_api_key or "").strip():
        try:
            user_key = normalize_key(x_llm_api_key)
        except ProviderError as exc:
            raise HTTPException(exc.status, exc.message) from None
    if user_key:
        if not (body.provider and body.model):
            raise HTTPException(422, "Choose a provider and a model to use your own API key.")
        if not is_approved(body.provider, body.model):
            raise HTTPException(422, "That model is not on the approved list for this provider.")
    elif body.provider or body.model:
        raise HTTPException(
            422, "provider and model can only be sent together with your own API key."
        )

    # Greetings and the like make no API call, so they are not counted. Embeddings always use
    # the server's key, so the per-minute limit applies in both modes; the daily total only
    # to answers written with the default key.
    if router.check_rules(body.question) is None:
        _acquire(request, uses_default_key=user_key is None)

    if user_key:
        target = LLMTarget(
            model=target_model(body.provider, body.model), api_key=user_key, source="user"
        )
    else:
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
