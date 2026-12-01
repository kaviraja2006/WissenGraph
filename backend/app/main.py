"""FastAPI application."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status

from app.config import get_settings
from app.db.chroma_client import ChromaStore
from app.db.neo4j_client import Neo4jClient
from app.llm.embed import Embedder
from app.models import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.neo4j = Neo4jClient(settings)
    app.state.chroma = ChromaStore(settings)
    app.state.embedder = Embedder(settings)
    try:
        yield
    finally:
        await app.state.neo4j.close()
        await app.state.embedder.aclose()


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
