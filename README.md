# WissenGraph

**An explainable, multi-hop GraphRAG Q&A engine for system design and distributed architecture.**

*Wissen* is German for "knowledge". The name is a nod to Wissen Technologies and to the knowledge graph at the core of the engine.

> **Status: phases 1–4 done.** The backend works end to end: the 92-node, 155-edge knowledge base is loaded into Neo4j AuraDB and ChromaDB, and `POST /api/query` streams retrieval, a cited answer and timings. The web app is not built yet. See the [development plan](docs/DEVELOPMENT_PLAN.md).

## The problem

Traditional RAG splits documentation into isolated chunks and relies on vector similarity alone. Consider this question:

> "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?"

The answer is a chain of dependencies. Similarity search tends to return fragments that mention the same words and can miss concepts connected only indirectly.

WissenGraph stores those connections explicitly. It combines a hierarchical **Neo4j** knowledge graph with a **ChromaDB** vector index, walks the graph from the best-matching concepts, and shows the reasoning path it used.

## Features

- **Intent routing:** greetings and off-topic messages get a short reply without running the graph pipeline.
- **Hybrid retrieval:** vector search and BM25 keyword search, merged with Reciprocal Rank Fusion, find the top 3 entry nodes. Strong text matches also go into the answer context.
- **Bounded multi-hop traversal:** 2–3 hops across dependency and trade-off edges, plus parent context.
- **Grounded streaming answers:** tokens arrive live over Server-Sent Events, built from the retrieved subgraph and citing node IDs.
- **Structured output:** a validated Pydantic payload with citations, related insights, subgraph and latency telemetry.
- **Interactive React Flow graph:** only the retrieved subgraph, colored by hierarchy level, with labeled relationships and a detail drawer.
- **Instant use:** works out of the box with the app's default key, within usage limits.
- **Bring your own key (optional):** add an OpenRouter, NVIDIA, Anthropic (Claude) or OpenAI key and pick from a curated list of reasoning models.
- **Benchmark:** retrieval Precision@K and multi-hop accuracy over a 15-question test suite.

## How it works

```
User message
      │
      ▼
0. Intent routing               greeting / small talk → fixed reply
      │
      ▼
1. Hybrid anchor retrieval      embed query (API) → ChromaDB + BM25 keyword search
      │                         off-topic (relevance check) → fixed reply
      │                         relevant → fuse results → top 3 nodes
      ▼
2. Multi-hop graph expansion    Neo4j AuraDB, Cypher, 2–3 hops
      │
      ▼
3. Subgraph assembly            rank, then split into citations and neighbors
      │
      ▼
4. Grounded generation          LLM through LiteLLM (default: OpenRouter)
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
| Graph database | Neo4j AuraDB Free (managed cloud) | Hierarchical nodes and typed relationships |
| Vector index | ChromaDB, stored locally | Semantic anchor discovery |
| Embeddings | Google Gemini embedding model via `google-genai` | Vectors for both nodes and queries |
| Keyword search | BM25 (`rank-bm25`) | Exact term matching |
| Backend | Python, FastAPI, Pydantic | Retrieval, traversal, SSE streaming, schemas |
| Model access | LiteLLM; default through OpenRouter | Server default from `.env`; optional user key for answers |
| Frontend | React, Vite, TypeScript, Tailwind CSS | Streaming Q&A interface |
| Visualization | React Flow (`@xyflow/react`) | Interactive subgraph canvas |
| Evaluation | Python (`eval.py`) | Latency, precision, recall, multi-hop accuracy |

## API keys

| Mode | What you do | What is used |
|---|---|---|
| Default | Nothing; just ask | The app's server-side key and model |
| Your own key | Open settings, choose a provider, paste the key, select a model | Your key for answer generation |

Your key is sent through the app's server to the provider with each request. The server is designed not to store or log it, and the browser forgets it on reload unless you choose to keep it for the tab. Embeddings always use the app's key.

## Project structure (planned)

```
WissenGraph/
├── README.md
├── docs/DEVELOPMENT_PLAN.md
├── .env.example
├── data/          knowledge_base.json, eval_questions.json
├── backend/       FastAPI app, ingest.py, eval.py, tests
└── frontend/      React + Vite app
```

## Getting started (planned)

These commands will work once the build phases are complete.

**Prerequisites:** Python 3.12, Node.js 24, a [Neo4j AuraDB Free](https://neo4j.com/product/auradb/) instance, and API keys for the embedding and answer models (one key if the same provider serves both).

```powershell
# 1. Configure
Copy-Item .env.example .env          # then add the AuraDB credentials, model names and API keys

# 2. Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python backend/ingest.py             # validates data/knowledge_base.json, then fills both stores
uvicorn app.main:app --reload --app-dir backend

# 3. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

| Service | Address |
|---|---|
| Web app | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Graph data | Neo4j Aura console |

## API (planned)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status of the API, Neo4j and ChromaDB |
| `POST` | `/api/query` | Ask a question; returns an SSE stream |
| `GET` | `/api/nodes/{id}` | Node definition with incoming and outgoing edges |
| `GET` | `/api/benchmark` | Latest evaluation results |
| `GET` | `/api/providers` | Supported providers and the default model |
| `POST` | `/api/models` | Check a user key and list approved models |

Stream events, in order: `retrieval` → `token` (repeated) → `final`. An `error` event ends the stream if a stage fails.

The final payload includes a `route`: `graph_rag`, `small_talk` or `off_topic`. The last two send only `token` and `final`.

## Evaluation

| Metric | Meaning |
|---|---|
| Precision@K | Share of the top K retrieved nodes that are expected for the question |
| Recall@K | Share of expected nodes found in the top K |
| Multi-hop accuracy | Share of questions whose full expected edge path appears in the subgraph |
| Routing accuracy | Share of sample messages sent to the expected route |
| Latency | Time spent in each pipeline stage |

No results yet. Latency design targets are about 25 ms for vector search, 40 ms for graph traversal and 450 ms for LLM generation. These are goals, not measurements. Query embedding, AuraDB and the LLM are all network calls, so actual times depend on the providers, region and answer length.

## Limitations

- Answers are only as good as the curated dataset.
- Each question is handled on its own; follow-ups that rely on chat history are not supported.
- The relevance check can misjudge ambiguous messages.
- Grounding and citation checks reduce unsupported claims but cannot rule them out.
- An internet connection is required. AuraDB Free pauses when idle and must then be resumed from the Aura console.
- Embedding and answer APIs have rate limits and may incur costs.

## Roadmap

- [x] Scaffold, AuraDB connection and data models
- [x] Dataset and dual-index ingestion
- [x] Intent routing, hybrid retrieval and graph traversal
- [x] LLM streaming API
- [ ] React and React Flow interface
- [ ] Bring-your-own-key settings and model dropdown
- [ ] 15-question benchmark
- [ ] Tests, error handling and setup check
