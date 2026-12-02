# WissenGraph

**A hierarchical GraphRAG Q&A system for technical knowledge bases.** It answers system-design and distributed-architecture questions by combining a **Neo4j** knowledge graph, a **ChromaDB** vector index and multi-hop graph reasoning, and it shows the reasoning path it used.

*Wissen* is German for "knowledge".

The whole stack runs on your machine with one command: **Neo4j Community (Docker)**, a **local embedding model** (no API key, no quota), ChromaDB on disk, a FastAPI backend and a React + React Flow web app. The only external call is the answer model, which goes through **OpenRouter**.

## The problem

Traditional RAG splits documentation into isolated chunks and relies on vector similarity alone. Consider this question:

> "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?"

The answer is a chain of dependencies: Event Sourcing → Eventual Consistency and Read Lag → Materialized View. Similarity search returns fragments that mention the same words and can miss concepts connected only indirectly. WissenGraph stores those connections explicitly, finds the best-matching concepts, walks the graph from them, and answers from the connected subgraph.

## How it meets the problem statement

| Requirement | How WissenGraph meets it | Where |
|---|---|---|
| Ingest a hierarchical dataset | System-design patterns: 92 concepts in 4 levels (domain, pattern, component, trade-off) with 155 typed edges | `data/knowledge_base.json`, `backend/ingest.py` |
| Open-source graph database | **Neo4j 5 Community** in Docker | `docker-compose.yml` |
| Vector index for hybrid retrieval | **ChromaDB** plus BM25 keyword search, merged with Reciprocal Rank Fusion | `backend/app/retrieval/` |
| Natural language to graph retrieval and multi-hop reasoning | Best-matching concepts become entry points; Cypher expands 2 to 3 hops across dependency and trade-off edges | `retrieval/expand.py`, `retrieval/rank.py` |
| Direct answer | Grounded answer written from the retrieved subgraph | `llm/generate.py` |
| Citations and source nodes | Every `[node-id]` in the answer is checked against the subgraph; each citation records whether it was used | `Citation` in `models.py` |
| Related insights and neighboring nodes | Neighbor cards name the concept each one connects to and the relationship | `NeighborInsight` in `models.py` |
| Visualization of the retrieved subgraph | React Flow canvas: only the retrieved subgraph, colored by level, labeled edges, node detail drawer | `frontend/src/components/GraphView.tsx` |
| Streaming responses | Server-Sent Events: `retrieval`, then `token` (repeated), then `final` | `backend/app/sse.py` |
| Structured output | A validated Pydantic `GraphRAGResponse` with route, answer, citations, neighbors, subgraph and telemetry | `backend/app/models.py` |
| Basic evaluation | Latency per stage, Precision@5, Recall@5, edge recall and multi-hop accuracy on 20 questions, plus routing accuracy and answer citation validity | `backend/eval.py`, Benchmark tab |

On "structured output": the answer text streams as free text, and the server wraps it in a schema-validated payload. The model itself is not asked to emit JSON, because that would conflict with token streaming.

## Quick start (local)

**Prerequisites:** Docker Desktop (running), Node.js 24, and an [OpenRouter](https://openrouter.ai) API key. Python 3.12 is needed only if you run the backend or the benchmark outside Docker.

**1. Configure.** Copy the template and fill in your OpenRouter model and key. `local.env` is git-ignored.

```powershell
Copy-Item .env.local.example local.env
```

In `local.env`, fill in these two lines (everything else is already set for the local stack):

```
DEFAULT_LLM_MODEL=openrouter/<vendor>/<model>
DEFAULT_LLM_API_KEY=<your OpenRouter key>
```

**2. Start Neo4j and the API** (Terminal 1, from the project root):

```powershell
docker compose --env-file local.env up -d --build
```

The first build downloads the embedding model (about 100 MB) into the image. On start, the API container loads the knowledge graph into Neo4j and the vectors into ChromaDB. Check it:

```powershell
docker compose ps                        # both services "Up", neo4j "healthy"
curl http://localhost:8000/api/health    # {"status":"ok", ...}
```

**3. Start the web app** (Terminal 2):

```powershell
cd frontend
npm install
npm run dev
```

| Service | Address |
|---|---|
| Web app | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 (user `neo4j`, password `wissengraph-local`, or whatever `NEO4J_LOCAL_PASSWORD` is set to) |

**Stop everything:** Ctrl+C in the frontend terminal, then `docker compose --env-file local.env down` (add `-v` to also delete the Neo4j and vector data).

### Things to try

- "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?" shows a streamed answer, citations, insight cards and the graph.
- "Vertical scaling is a bottleneck. What helps, and how is it implemented?" follows a three-edge chain.
- "hi" gets a fixed greeting, and "best pizza topping" is turned away as off-topic. Neither runs the graph pipeline.
- Open the **Benchmark** tab for the saved evaluation results.

### Running the backend without Docker (optional)

Only needed if you want to edit Python and see changes immediately. Keep the database in Docker, and point the scripts at `local.env`:

```powershell
docker compose --env-file local.env up -d neo4j
docker compose --env-file local.env stop api          # free port 8000

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

$env:ENV_FILE="local.env"
python backend/ingest.py --cache-only --cache-path data/kb_embeddings_local.json
python backend/check_setup.py
uvicorn app.main:app --app-dir backend
```

## How it works

```
User message
      │
      ▼
0. Intent routing               greeting / small talk → fixed reply
      │
      ▼
1. Hybrid anchor retrieval      local embedding → ChromaDB  +  BM25 keyword search
      │                         off-topic (relevance check) → fixed reply
      │                         relevant → Reciprocal Rank Fusion → top 3 entry nodes
      ▼
2. Multi-hop graph expansion    Neo4j Community, Cypher, 2–3 hops
      │
      ▼
3. Subgraph assembly            rank, then split into citations and neighbors
      │
      ▼
4. Grounded generation          answer model through LiteLLM (OpenRouter)
      │
      ├──► streamed tokens ───────► chat answer panel
      └──► structured payload ────► citations, insight cards, React Flow graph
```

Why both vector and keyword search: embeddings find paraphrases ("stop a slow dependency taking everything down" finds Circuit Breaker), and BM25 catches exact terms ("CQRS", "Kafka"). Why a graph: the trade-off and remedy concepts are connected only through edges, so expanding from the entry nodes finds them even when the question never mentions them.

## Knowledge model

### Four levels

| Level | Meaning | Count | Examples |
|---|---|---|---|
| L1 | Domain | 11 | Reliability, Performance Efficiency, Scalability and Traffic Management, Data Storage and Caching |
| L2 | Pattern / concept | 42 | CQRS, Event Sourcing, Saga, Circuit Breaker, Caching |
| L3 | Component / mechanism | 23 | Append-Only Event Store, Asynchronous Message Queue Buffer, Round Robin Load Balancing |
| L4 | Trade-off / failure mode | 16 | Eventual Consistency and Read Lag, Persistent Fault Amplification, Cache Stale Data and Maintenance Overhead |

### Five relationships

| Edge | Direction | Example |
|---|---|---|
| `PART_OF` | child → parent | Component → its pattern or domain (86 edges) |
| `DEPENDS_ON` | dependent → dependency | Event Sourcing → Append-Only Event Store |
| `CAUSES_TRADEOFF` | pattern → trade-off | Event Sourcing → Eventual Consistency and Read Lag |
| `MITIGATED_BY` | trade-off → remedy | Eventual Consistency and Read Lag → Materialized View |
| `ALTERNATIVE_TO` | either way | Two patterns that solve the same problem |

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Graph database | Neo4j 5 Community, Docker | Hierarchical nodes and typed relationships |
| Vector index | ChromaDB, on disk | Semantic entry-point discovery |
| Embeddings | `BAAI/bge-small-en-v1.5` through `fastembed` (ONNX, runs locally) | Vectors for nodes and queries; no key, no quota |
| Keyword search | BM25 (`rank-bm25`) | Exact term matching |
| Backend | Python, FastAPI, Pydantic | Retrieval, traversal, SSE streaming, schemas |
| Answer model | LiteLLM, through OpenRouter | Grounded answers; optional user key for other providers |
| Frontend | React, Vite, TypeScript | Streaming Q&A interface |
| Visualization | React Flow (`@xyflow/react`) | Interactive subgraph canvas |
| Evaluation | Python (`eval.py`) | Latency, precision, recall, multi-hop accuracy |
| Tests | pytest, Vitest | Backend logic and the browser's stream reader |

## Settings

Everything is read from `local.env` (Docker Compose passes the relevant values into the API container; the backend scripts read it when `ENV_FILE=local.env` is set). The values that matter:

| Setting | Value | Why |
|---|---|---|
| `EMBEDDING_MODEL` | `local/BAAI/bge-small-en-v1.5` | The `local/` prefix selects the on-machine model |
| `RELEVANCE_THRESHOLD` | `0.61` | Chosen with `python backend/routing_check.py` for this model; the 0.68 that suited a cloud embedding wrongly turns away valid questions |
| `MAX_SUBGRAPH_NODES` | `16` | At the default of 12, chains of three or more hops are cut off |
| `DEFAULT_LLM_MODEL`, `DEFAULT_LLM_API_KEY` | your OpenRouter model and key | The only external service |

Vectors from different embedding models cannot be compared. If you change `EMBEDDING_MODEL`, use a fresh `CHROMA_PATH` or run `python backend/ingest.py --reset`.

### Bring your own key (optional)

The settings panel in the web app lets a user paste their own OpenRouter, NVIDIA, Anthropic or OpenAI key and choose an approved model (`data/model_catalog.json`). The key travels in a request header through the server to the provider; the server does not store or log it, and the browser forgets it on reload unless you choose to keep it for the tab. Embeddings never use a user key, because they run locally.

## Evaluation

Run it against the local stack:

```powershell
$env:ENV_FILE="local.env"
python backend/eval.py --hops 3 --with-llm
```

It runs the 20 questions in `data/eval_questions.json` (each lists the expected nodes and the expected edge path), plus 34 routing cases, and writes `data/benchmark_results.json`, which the Benchmark tab displays. Without `--with-llm` it scores retrieval only and needs no answer-model calls.

| Metric | Meaning |
|---|---|
| Precision@5 | Share of the top 5 retrieved nodes that are expected. It cannot reach 100% when a question expects fewer than 5 nodes, so read it with the ceiling |
| Recall@5 | Share of expected nodes found in the top 5 |
| Edge recall | Share of expected edges present in the subgraph |
| Multi-hop accuracy | Share of questions with a chain of 2 or more edges whose full path appears in the subgraph |
| Routing accuracy | Share of sample messages sent to the expected route |
| Citation validity | Share of `[node-id]` citations in generated answers that exist in the subgraph |
| Latency | Time per pipeline stage, and first-token and total time with the answer model |

### Results

Measured on this setup (Neo4j Community in Docker, local embeddings, 3 hops, free OpenRouter reasoning model):

| Result | Value |
|---|---|
| Precision@5 | 63% (ceiling 70%) |
| Recall@5 | 92% |
| Edge recall | 97.9% |
| Multi-hop accuracy | 94.7% (18 of 19 questions with a chain of 2 or more edges) |
| Routing accuracy | 100% (34 of 34; no in-scope question turned away) |
| Answers | 20 of 20 generated; 63 citations, 0 invalid |

| Latency (median) | |
|---|---|
| Embedding (local) | 12 ms |
| Vector search | 3 ms |
| Keyword search | 1 ms |
| Graph traversal | 21 ms |
| Ranking | under 1 ms |
| **Retrieval total** | **39 ms** |
| First answer token | about 4.7 s |
| Full answer | about 5.8 s |

The wait for an answer is dominated by the answer model, not by retrieval.

How to read these honestly:

- Questions q01 to q15 were written from the knowledge graph before any tuning. q16 to q20 are deeper chains (three or four edges) added afterwards, and `MAX_SUBGRAPH_NODES=16` was chosen after seeing them. Treat the multi-hop score as "good on this set", not as a guarantee for new questions.
- The one incomplete chain is q20, a four-edge path (Event-driven, eventual consistency and duplicates, N-tier, Big Ball of Mud, Microservices) that loses its last link.
- Some deep-chain nodes fall outside the top 5, which lowers Recall@5 even though the chain is present in the subgraph (q07, q08, q16, q18, q19, q20).
- A 20-question set is a sanity check, not a statistical benchmark.

## Project structure

```
WissenGraph/
├── README.md
├── docker-compose.yml     Neo4j Community + the API
├── .env.local.example     template for local.env (copy it; local.env is git-ignored)
├── docs/DEVELOPMENT_PLAN.md
├── data/                  knowledge_base.json, eval_questions.json, routing_cases.json,
│                          model_catalog.json, kb_embeddings_local.json (vector cache),
│                          benchmark_results.json (written by eval.py)
├── backend/
│   ├── Dockerfile         the API image (embedding model baked in)
│   ├── app/               FastAPI app: retrieval/, llm/, db/, pipeline, routes
│   ├── ingest.py          loads the knowledge base into Neo4j and ChromaDB
│   ├── check_setup.py     checks this machine is ready and says how to fix what is not
│   ├── search.py          try retrieval from the command line
│   ├── eval.py            runs the benchmark
│   ├── routing_check.py   checks intent routing and suggests a threshold
│   └── tests/             pytest
└── frontend/              React + Vite app (src/, Vitest tests next to the code)
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status of the API, Neo4j and ChromaDB |
| `POST` | `/api/query` | Ask a question; returns an SSE stream |
| `GET` | `/api/nodes/{id}` | Node definition with incoming and outgoing edges |
| `GET` | `/api/benchmark` | Latest evaluation results |
| `GET` | `/api/providers` | Supported providers and the default model |
| `POST` | `/api/models` | Check a user key and list approved models |

`POST /api/query` takes `{"question": "...", "max_hops": 2 | 3}`. Stream events, in order: `retrieval` (the subgraph and timings, sent before generation starts) → `token` (repeated) → `final` (the complete `GraphRAGResponse`). An `error` event ends the stream if a stage fails; what was already sent stays valid, so a model failure still leaves the graph on screen. The final payload includes a `route`: `graph_rag`, `small_talk` or `off_topic`; the last two send only `token` and `final`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest backend      # 292 backend tests
cd frontend; npm test                         # stream reader and answer rendering
```

## Troubleshooting

Run `python backend/check_setup.py` first (with `$env:ENV_FILE="local.env"`): it names the problem and the fix.

| Symptom | Cause and fix |
|---|---|
| `docker compose` cannot connect to the Docker API | Docker Desktop is not running. Start it and retry |
| Banner: "The server is not reachable" | The API container is down. Check `docker compose ps` and `docker compose logs api`, then restart with `docker compose --env-file local.env up -d` |
| `npm run dev` says another Vite process is running | One is already serving the app. Open http://localhost:5173, or stop the old process (`Stop-Process -Id <PID from the message>`) and retry |
| API unhealthy right after start | Neo4j takes about 10 to 30 seconds to become healthy; the API waits for it. Re-check `docker compose ps` |
| Answers fail with an error mentioning the answer model | Check `DEFAULT_LLM_MODEL` and `DEFAULT_LLM_API_KEY` in `local.env`, then `docker compose --env-file local.env up -d` to apply them. Free OpenRouter models can be rate limited; wait a minute or choose another model |
| "Too many requests" (429) | The per-minute or daily limit for the default key. Wait, or add your own key in the model settings |
| "The collection was built with embedding model ..." | `EMBEDDING_MODEL` changed. Use a fresh `CHROMA_PATH` or run `python backend/ingest.py --reset` |
| Search results feel stale after editing `knowledge_base.json` | Re-ingest (`python backend/ingest.py --cache-path data/kb_embeddings_local.json`; only changed nodes are re-embedded), then restart the API |
| Valid questions are turned away as off-topic | The relevance threshold does not suit the embedding model. Run `python backend/routing_check.py` and set `RELEVANCE_THRESHOLD` to the value it suggests |
| Slow installs or lock errors on `node_modules` or `.venv` | OneDrive is syncing them. Exclude those folders from sync, or move the project out of OneDrive |

## Limitations

- Answers are only as good as the curated dataset (92 concepts).
- Each question is handled on its own; follow-ups that rely on chat history are not supported.
- The relevance check can misjudge ambiguous messages.
- Grounding and citation checks reduce unsupported claims but cannot rule them out.
- The answer model needs an internet connection and an OpenRouter key; free models are slow to first token and rate limited.
- The evaluation set is small and the retrieval settings were tuned with it in view.

## Optional: cloud deployment

The same code also runs as a hosted app: Neo4j AuraDB Free, Gemini embeddings and a Render web service, with a Netlify front end. Setting `EMBEDDING_MODEL` to a Gemini model (without the `local/` prefix) switches the embedding path back to the Google API. This is not needed for the local setup. The deployment configuration lives in `render.yaml`, `.env.example` and the workflows in `.github/workflows/`; a free AuraDB instance needs a periodic write to avoid pausing (`backend/keep_alive.py`), and a free Render service needs a periodic ping (`/api/ping`). The vector cache for the Gemini model is `data/kb_embeddings.json`; the local model uses `data/kb_embeddings_local.json`.
