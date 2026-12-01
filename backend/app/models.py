"""Pydantic schemas shared by ingestion, retrieval and the API."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ID_PREFIX_BY_LEVEL = {1: "dom-", 2: "pat-", 3: "cmp-", 4: "trd-"}
NODE_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)+$"

Level = Literal[1, 2, 3, 4]
Provider = Literal["openrouter", "nvidia_nim", "anthropic", "openai"]
Route = Literal["graph_rag", "small_talk", "off_topic"]
NodeRole = Literal["anchor", "primary", "match", "neighbor", "context"]


class EdgeType(StrEnum):
    PART_OF = "PART_OF"
    DEPENDS_ON = "DEPENDS_ON"
    CAUSES_TRADEOFF = "CAUSES_TRADEOFF"
    MITIGATED_BY = "MITIGATED_BY"
    ALTERNATIVE_TO = "ALTERNATIVE_TO"


# --- Knowledge graph ---------------------------------------------------------


class Node(BaseModel):
    id: str = Field(pattern=NODE_ID_PATTERN)
    title: str = Field(min_length=1)
    level: Level
    domain: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def id_prefix_matches_level(self) -> "Node":
        prefix = ID_PREFIX_BY_LEVEL[self.level]
        if not self.id.startswith(prefix):
            raise ValueError(f"level {self.level} node id must start with '{prefix}'")
        return self


class Edge(BaseModel):
    source: str = Field(pattern=NODE_ID_PATTERN)
    target: str = Field(pattern=NODE_ID_PATTERN)
    type: EdgeType
    note: str = Field(min_length=1)


# --- Requests ----------------------------------------------------------------


class QueryRequest(BaseModel):
    """A user's API key is sent in a header, never in this body."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)
    max_hops: Literal[2, 3] = 2
    provider: Provider | None = None
    model: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def provider_and_model_together(self) -> "QueryRequest":
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider and model must be sent together")
        return self


class ModelListRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Provider


class ProviderOut(BaseModel):
    id: Provider
    label: str
    key_hint: str


class ProvidersResponse(BaseModel):
    providers: list[ProviderOut]
    default_model: str | None = None  # display name only; the server's key is never exposed


class ModelOption(BaseModel):
    id: str
    label: str
    recommended: bool = False


# --- Responses ---------------------------------------------------------------


class SubgraphNode(Node):
    role: NodeRole
    score: float = Field(ge=0, le=1)


class Subgraph(BaseModel):
    nodes: list[SubgraphNode] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


class Citation(BaseModel):
    node_id: str
    title: str
    level: Level
    score: float = Field(ge=0, le=1)
    cited_in_answer: bool


class NeighborInsight(BaseModel):
    node_id: str
    title: str
    relation: EdgeType
    connected_to: str
    summary: str


class Telemetry(BaseModel):
    """Stage timings in milliseconds. A skipped stage stays None."""

    route_ms: float | None = None
    embed_ms: float | None = None
    vector_ms: float | None = None
    keyword_ms: float | None = None
    graph_ms: float | None = None
    rank_ms: float | None = None
    first_token_ms: float | None = None
    llm_ms: float | None = None
    total_ms: float | None = None


class GraphRAGResponse(BaseModel):
    route: Route
    answer: str
    model: str | None = None
    key_source: Literal["default", "user"] | None = None
    citations: list[Citation] = Field(default_factory=list)
    neighbors: list[NeighborInsight] = Field(default_factory=list)
    subgraph: Subgraph = Field(default_factory=Subgraph)
    telemetry: Telemetry = Field(default_factory=Telemetry)
    invalid_citations: list[str] = Field(default_factory=list)


class NodeDetail(BaseModel):
    node: Node
    outgoing: list[Edge] = Field(default_factory=list)
    incoming: list[Edge] = Field(default_factory=list)


class ComponentHealth(BaseModel):
    status: Literal["ok", "not_configured", "error"]
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    neo4j: ComponentHealth
    chromadb: ComponentHealth
