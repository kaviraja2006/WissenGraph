"""Application settings, read from the environment and the root .env file."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# litellm loads the nearest .env into the process environment when it is imported (unless it is in
# production mode), and environment variables outrank the settings file, so ENV_FILE=local.env
# would silently be overridden by .env. The app reads its settings itself and passes keys
# explicitly, so litellm has no use for that.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # ENV_FILE=local.env (relative to the project root) switches to another settings file.
        env_file=ROOT_DIR / os.environ.get("ENV_FILE", ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Neo4j AuraDB
    neo4j_uri: str | None = None
    neo4j_username: str | None = None
    neo4j_password: SecretStr | None = None
    neo4j_database: str | None = None
    neo4j_timeout_seconds: float = 10.0
    # Opt-in: keep a free AuraDB instance awake from inside the API. Only useful on a host that
    # stays running; the scheduled GitHub workflow works wherever the API sleeps.
    enable_neo4j_keepalive: bool = False
    neo4j_keepalive_hours: float = 24.0

    # ChromaDB (local)
    chroma_path: Path = BACKEND_DIR / ".chroma"

    # Models
    embedding_model: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_batch_size: int = 50
    embedding_timeout_seconds: float = 30.0
    default_llm_model: str | None = None
    default_llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 60.0
    # "low", "medium" or "high" for the default model; unset leaves the model's own default.
    # Reasoning models spend most of the time to first token thinking, so "low" is faster.
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = None
    sse_keepalive_seconds: float = 10.0
    llm_num_retries: int = 1  # before the first token only
    # Low temperature keeps answers close to the context. Models that reject it drop it.
    llm_temperature: float | None = 0.1

    # Browser origins allowed to call the API from another address (CORS). The local dev server
    # and the deployed web app are always allowed; CORS_ORIGINS adds more, comma separated
    # (for example a Netlify deploy preview). Same-origin and proxied requests need none of this.
    frontend_url: str = "https://wissen-graph.netlify.app"
    cors_origins: str = ""

    @property
    def allowed_origins(self) -> list[str]:
        extra = [o.strip() for o in self.cors_origins.split(",")]
        base = ["http://localhost:5173", "http://127.0.0.1:5173", self.frontend_url, *extra]
        return list(dict.fromkeys(o.rstrip("/") for o in base if o.strip()))

    # Usage limits for the default key
    rate_limit_per_minute: int = 10
    daily_request_limit: int = 500
    max_question_chars: int = 1000
    max_output_tokens: int = 4000

    # Intent routing
    relevance_threshold: float | None = None
    enable_intent_check: bool = False

    # Retrieval (starting values, tuned with the benchmark)
    vector_top_k: int = 8
    keyword_top_k: int = 8
    rrf_k: int = 60
    anchor_count: int = 3
    text_match_count: int = 5
    vector_weight: float = 1.0
    keyword_weight: float = 0.7  # BM25 is noisier than embeddings
    min_hit_similarity: float = 0.6  # unnamed hits below this are not anchors or matches
    reverse_hop_factor: float = 0.5  # walking a causal edge backwards after the first hop
    hub_degree: int = 6  # a node with this many meaning-carrying edges is a hub
    hub_factor: float = 0.6  # applied when a path passes through a hub
    min_path_score: float = 0.25  # weaker walked nodes are dropped, not used as filler
    default_max_hops: int = 2
    hop_decay: float = 0.7
    max_primary_nodes: int = 6
    max_subgraph_nodes: int = 12
    edge_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "CAUSES_TRADEOFF": 1.0,
            "MITIGATED_BY": 1.0,
            "DEPENDS_ON": 0.9,
            "ALTERNATIVE_TO": 0.5,
        }
    )

    @field_validator("edge_weights")
    @classmethod
    def weights_in_range(cls, value: dict[str, float]) -> dict[str, float]:
        """Scores must stay in 0..1, so no weight may exceed 1."""
        for name, weight in value.items():
            if not 0 <= weight <= 1:
                raise ValueError(f"edge weight {name}={weight} must be between 0 and 1")
        return value

    @field_validator("chroma_path")
    @classmethod
    def chroma_path_from_project_root(cls, value: Path) -> Path:
        """A relative CHROMA_PATH means "from the project root", not from wherever the command
        was run, so scripts started in backend/ do not create a second, empty vector store."""
        return value if value.is_absolute() else ROOT_DIR / value

    @field_validator("hop_decay")
    @classmethod
    def decay_in_range(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("hop_decay must be above 0 and at most 1")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
