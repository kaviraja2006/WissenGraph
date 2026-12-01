# WissenGraph

**An explainable, multi-hop GraphRAG Q&A engine for system design and distributed architecture.**

*Wissen* is German for "knowledge". The name is a nod to Wissen Technologies and to the knowledge graph at the core of the engine.

> **Status: planning.** No application code exists yet. Setup commands and project structure below describe the planned build. See the [development plan](docs/DEVELOPMENT_PLAN.md).

## The problem

Traditional RAG splits documentation into isolated chunks and relies on vector similarity alone. Consider this question:

> "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?"

The answer is a chain of dependencies. Similarity search tends to return fragments that mention the same words and can miss concepts connected only indirectly.

WissenGraph stores those connections explicitly. It combines a hierarchical **Neo4j** knowledge graph with a **ChromaDB** vector index, walks the graph from the best-matching concepts, and shows the reasoning path it used.

## Features

- **Hybrid anchor retrieval:** vector search plus exact name and alias matching finds the top 3 entry nodes.
- **Bounded multi-hop traversal:** 2–3 hops across dependency and trade-off edges, plus parent context.
- **Grounded streaming answers:** tokens arrive live over Server-Sent Events, built from the retrieved subgraph and citing node IDs.
- **Structured output:** a validated Pydantic payload with citations, related insights, subgraph and latency telemetry.
- **Interactive React Flow graph:** only the retrieved subgraph, colored by hierarchy level, with labeled relationships and a detail drawer.
- **Benchmark:** retrieval Precision@K and multi-hop accuracy over a 15-question test suite.

## How it works

```
User question
      │
      ▼
1. Hybrid anchor retrieval      ChromaDB + keyword/alias match → top 3 nodes
      │
      ▼
2. Multi-hop graph expansion    Neo4j Cypher, 2–3 hops
      │
      ▼
3. Subgraph assembly            rank, then split into citations and neighbors
      │
      ▼
4. Grounded generation          hosted LLM through LiteLLM
      │
      ├──► streamed tokens ───────► chat answer panel
      └──► structured payload ────► citations, insight cards, React Flow graph
```

## Knowledge model

### Four levels

| Level | Meaning | Examples |
|---|---|---|
| L1 | Domain | Distributed Systems, Data Engineering, Microservices, Resilience & Networking |
| L2 | Pattern / concept | CQRS, Event Sourcing, Saga Pattern, Consistent Hashing, Circuit Breaker |
| L3 | Component / mechanism | Event Store, Kafka Partition Log, Virtual Nodes, Orchestrator |
| L4 | Trade-off / failure mode | Eventual Consistency, High Read Latency, Split-Brain, Cascading Failure |

### Five relationships

| Edge | Direction | Example |
|---|---|---|
| `PART_OF` | child → parent | Event Store → Event Sourcing |
| `DEPENDS_ON` | dependent → dependency | Event Sourcing → Event Store |
| `CAUSES_TRADEOFF` | pattern → trade-off | Event Sourcing → High Read Latency |
| `MITIGATED_BY` | trade-off → remedy | High Read Latency → CQRS |
| `ALTERNATIVE_TO` | either way | Saga Pattern ↔ Two-Phase Commit |

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Graph database | Neo4j Community Edition (Docker) | Hierarchical nodes and typed relationships |
| Vector index | ChromaDB with its default local embedding model | Semantic anchor discovery |
| Backend | Python, FastAPI, Pydantic | Retrieval, traversal, SSE streaming, schemas |
| LLM access | LiteLLM with a hosted API | Provider chosen in `.env` |
| Frontend | React, Vite, TypeScript, Tailwind CSS | Streaming Q&A interface |
| Visualization | React Flow (`@xyflow/react`) | Interactive subgraph canvas |
| Evaluation | Python (`eval.py`) | Latency, precision, recall, multi-hop accuracy |

## Project structure (planned)

```
WissenGraph/
├── README.md
├── docs/DEVELOPMENT_PLAN.md
├── docker-compose.yml
├── .env.example
├── data/          knowledge_base.json, eval_questions.json
├── backend/       FastAPI app, ingest.py, eval.py, tests
└── frontend/      React + Vite app
```

## Getting started (planned)

These commands will work once the build phases are complete.

**Prerequisites:** Python 3.12, Node.js 24, Docker Desktop (running), and an API key for a hosted LLM provider.

```powershell
# 1. Configure
Copy-Item .env.example .env          # then set LLM_MODEL, the API key and NEO4J_PASSWORD

# 2. Start Neo4j
docker compose up -d

# 3. Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python backend/ingest.py             # first run downloads the embedding model
uvicorn app.main:app --reload --app-dir backend

# 4. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

| Service | Address |
|---|---|
| Web app | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 |

## API (planned)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status of the API, Neo4j and ChromaDB |
| `POST` | `/api/query` | Ask a question; returns an SSE stream |
| `GET` | `/api/nodes/{id}` | Node definition with incoming and outgoing edges |
| `GET` | `/api/benchmark` | Latest evaluation results |

Stream events, in order: `retrieval` → `token` (repeated) → `final`. An `error` event ends the stream if a stage fails.

## Evaluation

| Metric | Meaning |
|---|---|
| Precision@K | Share of the top K retrieved nodes that are expected for the question |
| Recall@K | Share of expected nodes found in the top K |
| Multi-hop accuracy | Share of questions whose full expected edge path appears in the subgraph |
| Latency | Time spent in each pipeline stage |

No results yet. Latency design targets are about 25 ms for vector search, 40 ms for graph traversal and 450 ms for LLM generation. These are goals, not measurements; hosted LLM time depends on the provider, model and answer length.

## Limitations

- Answers are only as good as the curated dataset.
- Grounding and citation checks reduce unsupported claims but cannot rule them out.

## Roadmap

- [ ] Scaffold, Docker and data models
- [ ] Dataset and dual-index ingestion
- [ ] Hybrid retrieval and graph traversal
- [ ] LLM streaming API
- [ ] React and React Flow interface
- [ ] 15-question benchmark
- [ ] Tests, error handling and setup check
