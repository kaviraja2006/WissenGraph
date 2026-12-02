# WissenGraph

**An explainable, multi-hop GraphRAG Q&A engine for system design and distributed architecture.**

*Wissen* is German for "knowledge". The name is a nod to Wissen Technologies and to the knowledge graph at the core of the engine.

> **Status: all eight phases done.** The backend streams retrieval, a cited answer and timings from `POST /api/query`, and the web app (`frontend/`) shows the answer, sources, related insights, telemetry and the retrieved subgraph in React Flow. Users can add their own OpenRouter, NVIDIA, Anthropic or OpenAI key and pick an approved model (`data/model_catalog.json`). The Benchmark tab shows retrieval and routing scores from `python backend/eval.py`. Run it with `uvicorn app.main:app` in `backend/` and `npm install && npm run dev` in `frontend/` (open http://localhost:5173). See the [development plan](docs/DEVELOPMENT_PLAN.md).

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
| Frontend | React, Vite, TypeScript (plain CSS) | Streaming Q&A interface |
| Visualization | React Flow (`@xyflow/react`) | Interactive subgraph canvas |
| Evaluation | Python (`eval.py`) | Latency, precision, recall, multi-hop accuracy |
| Tests | pytest, Vitest | Backend logic and the browser's stream reader |

## API keys

| Mode | What you do | What is used |
|---|---|---|
| Default | Nothing; just ask | The app's server-side key and model |
| Your own key | Open settings, choose a provider, paste the key, select a model | Your key for answer generation |

Your key is sent through the app's server to the provider with each request. The server is designed not to store or log it, and the browser forgets it on reload unless you choose to keep it for the tab. Embeddings always use the app's key.

## Project structure

```
WissenGraph/
├── README.md
├── docs/DEVELOPMENT_PLAN.md
├── .env.example           settings template (copy to .env)
├── data/                  knowledge_base.json, eval_questions.json, routing_cases.json,
│                          model_catalog.json, benchmark_results.json (written by eval.py)
├── backend/
│   ├── app/               FastAPI app: retrieval/, llm/, db/, pipeline, API routes
│   ├── ingest.py          loads the knowledge base into Neo4j and ChromaDB
│   ├── check_setup.py     checks this machine is ready and says how to fix what is not
│   ├── keep_alive.py      one tiny write so a free AuraDB instance does not pause
│   ├── search.py          try retrieval from the command line
│   ├── eval.py            runs the benchmark
│   ├── routing_check.py   checks intent routing and suggests a threshold
│   └── tests/             pytest
└── frontend/              React + Vite app (src/, Vitest tests next to the code)
```

## Getting started

**Prerequisites:** Python 3.12, Node.js 24, a [Neo4j AuraDB Free](https://neo4j.com/product/auradb/) instance, and API keys for the embedding and answer models (one key if the same provider serves both).

```powershell
# 1. Configure
Copy-Item .env.example .env          # then add the AuraDB credentials, model names and API keys

# 2. Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python backend/ingest.py             # validates data/knowledge_base.json, then fills both stores
python backend/check_setup.py        # confirms everything is in place; tells you how to fix what is not
uvicorn app.main:app --app-dir backend

# 3. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

On macOS or Linux use `cp .env.example .env` and `source .venv/bin/activate`.

| Service | Address |
|---|---|
| Web app | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Graph data | Neo4j Aura console |

Restart the API after re-ingesting: it builds its keyword index from the knowledge base file at startup.

**Run the tests**

```powershell
cd backend; pytest                   # backend
cd ../frontend; npm test             # stream reader and answer rendering
python backend/eval.py               # the benchmark (about 50 embedding calls; --with-llm adds 15 answers)
```

## Keeping AuraDB Free awake

A free AuraDB instance pauses after about 72 hours without activity, and (per Neo4j's free-tier terms) only a write resets that timer. `python backend/keep_alive.py` runs one tiny write that creates and deletes a throwaway `:KeepAlive` node, so nothing is left behind and the concept data is never touched.

- **Scheduled (recommended):** `.github/workflows/aura-keepalive.yml` runs it every day at 03:00 UTC, which works even when the deployed API sleeps. Add `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` as repository secrets (Settings, Secrets and variables, Actions), then run the workflow once by hand from the Actions tab to check it.
- **Inside the API (only for a host that stays running):** set `ENABLE_NEO4J_KEEPALIVE=true` (and optionally `NEO4J_KEEPALIVE_HOURS`, default 24). It is off by default so local runs and tests start no background work.

## Running locally and deployed

The same code runs in both places; only configuration differs.

| | Local | Deployed |
|---|---|---|
| Web app | http://localhost:5173 (`npm run dev`) | https://wissen-graph.netlify.app |
| API address the web app uses | empty `VITE_API_URL`: relative `/api`, proxied to `127.0.0.1:8000` by Vite | `VITE_API_URL=https://<your-service>.onrender.com` set in Netlify (Site settings, Environment variables), then redeploy: Vite reads it at build time |
| Browsers allowed by the API (CORS) | `http://localhost:5173` and `http://127.0.0.1:5173` | `FRONTEND_URL` (defaults to the Netlify address above); add more with `CORS_ORIGINS` (comma separated, e.g. a deploy preview) |

Nothing needs to change to switch between them: leave `VITE_API_URL` unset on your machine.

## Deploying the API on Render Free

`render.yaml` is a Render Blueprint for the API (the web app is a separate static site). It health-checks `/api/ping`, which makes no database calls, so a deploy still goes live while AuraDB is paused. Set the secret values (AuraDB, embedding and answer-model keys) in the Render dashboard; they are marked `sync: false` and never live in Git.

**Embeddings need no API calls on deploy.** The build runs `python backend/ingest.py --cache-only`, which fills ChromaDB from the committed `data/kb_embeddings.json` (one vector per concept, with a hash of the text it was made from) and syncs AuraDB. No `EMBEDDING_API_KEY` is used at build time, though the running API still needs it to embed questions. The file is plain JSON rather than the `backend/.chroma` folder because Chroma's files are binary and machine-specific.

After you edit `data/knowledge_base.json` or change `EMBEDDING_MODEL`, refresh the cache before deploying: run `python backend/ingest.py` locally (it embeds only what changed and rewrites the cache) and commit `data/kb_embeddings.json`. If you forget, the Render build fails immediately with a message listing the stale nodes instead of spending embedding quota. With a local ChromaDB that is already current, `python backend/ingest.py --export-from-chroma` creates the cache with no API or Neo4j calls.

A free Render service spins down after 15 minutes without traffic and then needs about a minute to start. A timer inside the app cannot prevent that, so `.github/workflows/render-keepawake.yml` pings the API from outside every 10 minutes:

1. Add the repository secret `RENDER_PING_URL` = `https://<your-service>.onrender.com/api/ping`.
2. Run the workflow once from the Actions tab to check it. Until the secret exists the job exits quietly.

Ping `/api/ping`, never `/api/health`: health runs live AuraDB and ChromaDB checks on every call. Scheduled runs can be delayed by a few minutes, and GitHub disables scheduled workflows after 60 days without repository activity (re-enable them in the Actions tab). A free service has 750 instance hours a month, enough for one service awake around the clock.

## Troubleshooting

Run `python backend/check_setup.py` first: it names the problem and the fix. The common ones:

| Symptom | Cause and fix |
|---|---|
| Banner: "The server is not reachable" | The API is not running. Start it with `uvicorn app.main:app --app-dir backend`, then press "Check again" |
| Banner or error mentions the graph database | AuraDB Free pauses after about 72 hours without a write. Resume the instance in the Aura console, and see "Keeping AuraDB Free awake" below to stop it happening |
| "Embedding rate limit reached" | A per-minute limit. The app already retries; wait a minute and try again |
| "The embedding API's daily quota is used up" | The free tier allows about 1000 embedding requests a day, and every node counts when you run `ingest.py` and every question counts at query time. It resets daily (the message says when). Wait, or use a key with a higher limit. The benchmark and `check_setup.py` use the quota too |
| "Too many requests" (429) | The per-minute or daily limit for the default key. Wait, or add your own key in the model settings |
| Search results feel stale after editing `knowledge_base.json` | Run `python backend/ingest.py` (only changed nodes are re-embedded), then restart the API |
| "The collection was built with embedding model ..." | `EMBEDDING_MODEL` changed. Run `python backend/ingest.py --reset` |
| Slow installs or lock errors on `node_modules`, `.venv` or `.chroma` | OneDrive is syncing them. Exclude those folders from sync, or move the project out of OneDrive |

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status of the API, Neo4j and ChromaDB |
| `POST` | `/api/query` | Ask a question; returns an SSE stream |
| `GET` | `/api/nodes/{id}` | Node definition with incoming and outgoing edges |
| `GET` | `/api/benchmark` | Latest evaluation results |
| `GET` | `/api/providers` | Supported providers and the default model |
| `POST` | `/api/models` | Check a user key and list approved models |

Stream events, in order: `retrieval` → `token` (repeated) → `final`. An `error` event ends the stream if a stage fails; what was already sent stays valid, so a model failure still leaves the graph on screen. Unexpected server failures also arrive as an `error` event (stage `server`) with details only in the server log.

The final payload includes a `route`: `graph_rag`, `small_talk` or `off_topic`. The last two send only `token` and `final`.

## Evaluation

| Metric | Meaning |
|---|---|
| Precision@K | Share of the top K retrieved nodes that are expected for the question |
| Recall@K | Share of expected nodes found in the top K |
| Multi-hop accuracy | Share of questions whose full expected edge path appears in the subgraph |
| Routing accuracy | Share of sample messages sent to the expected route |
| Latency | Time spent in each pipeline stage |

Measured with `python backend/eval.py` (15 questions in `data/eval_questions.json`, 2 hops, 34 routing cases; results in `data/benchmark_results.json` and the Benchmark tab). The expected answers were written from the knowledge graph before any tuning.

| Result | Value |
|---|---|
| Precision@5 | 63% (the ceiling is 65%, because some questions expect fewer than 5 nodes) |
| Recall@5 | 95% |
| Multi-hop accuracy | 100% (14 questions with a chain of 2 or more edges) |
| Edge recall | 100% |
| Routing accuracy | 100% (34 of 34; no in-scope question turned away) |

Median latency per stage, retrieval only: embedding 543 ms, vector search 2 ms, keyword search 1 ms, graph traversal 204 ms, ranking under 1 ms, 747 ms in total. Generation latency and citation validity are measured with `--with-llm`, which has not been run yet. The design targets of about 25 ms for vector search and 40 ms for graph traversal are met for vector search but not for the AuraDB walk, which is dominated by the network round trip.

Two questions have an expected node outside the top 5. The clearest case is the one about queue-based load leveling, where the overlapping Event-Driven Message Queues pattern ranks first. That points at the knowledge base (overlapping messaging concepts), not at the ranking weights. With only 15 questions, treat the scores as a sanity check, not a promise about new questions.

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
- [x] React and React Flow interface
- [x] Bring-your-own-key settings and model dropdown
- [x] 15-question benchmark
- [x] Tests, error handling and setup check
