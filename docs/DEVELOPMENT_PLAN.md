# WissenGraph development plan

This document explains how the application works, what each part of the code does, and the order in which to build it. The overview is in the [README](../README.md).

## 1. The big picture

```
 OFFLINE (run once)                      ONLINE (every question)

 knowledge_base.json                     React UI  (chat + React Flow)
         │                                   │  POST /api/query      ▲ SSE
     ingest.py                               ▼                       │
      ├──► Neo4j AuraDB (nodes + edges) ◄── FastAPI pipeline ────────┘
      └──► embedding API ──► ChromaDB   ◄──  embed → anchors → expand → rank → generate
                                                │                             │
                                          embedding API            hosted LLM (LiteLLM)
```

- **Neo4j AuraDB** (cloud, free tier) answers "how are these concepts connected?"
- **ChromaDB** (local) answers "which concepts sound like this question?"
- **The embedding API** turns node text (at ingestion) and each question (at runtime) into vectors, using the same model for both.
- **`node_id`** is the shared key between the two stores.
- **BM25 keyword search** (local) answers "which concepts use the same terms as this question?"
- **The LLM** only writes the explanation. Retrieval decides which facts it sees.

### The hybrid pipeline

The search stage has two roles:

1. **Anchor finder:** vector and keyword matches pick the starting nodes, and Neo4j runs fixed, parameterized Cypher from them. The LLM never writes Cypher.
2. **Context provider:** the matched nodes' descriptions are merged with the graph paths into one LLM prompt.

### Intent routing

Not every message should trigger retrieval. Each one gets a route:

```
message
   │
   ▼
[1. Rule check] ── greeting / small talk ──► route="small_talk"  (fixed reply, no API calls)
   │
   ▼
embed query ──► vector search + keyword search
   │
   ▼
[2. Relevance check] ── off-topic / emotional ──► route="off_topic"  (fixed reply, no graph, no LLM)
   │ relevant
   ▼
fuse ──► expand (Neo4j) ──► rank ──► generate      route="graph_rag"
```

### Which key writes the answer

| Mode | When | Key | Model |
|---|---|---|---|
| **Default (primary)** | The user enters nothing | Your key, kept on the server | `DEFAULT_LLM_MODEL`, fixed by the server |
| **Bring your own key (secondary)** | The user adds a key in settings | The user's OpenRouter, NVIDIA, Anthropic (Claude) or OpenAI key | Chosen from a filtered dropdown of reasoning models |

Answers in both modes go through LiteLLM. In default mode the call goes to OpenRouter with `DEFAULT_LLM_MODEL` and `DEFAULT_LLM_API_KEY`. Embeddings use the Google Gen AI SDK and **always** the server's embedding key, because queries must use the same model as the stored vectors.

## 2. Code layout

```
.env.example                settings template
.gitignore                  excludes .env, .venv, node_modules, .chroma
data/
  knowledge_base.json       nodes and edges
  eval_questions.json       15 questions with expected answers
  routing_cases.json        sample messages with expected routes
  model_catalog.json        approved reasoning models per provider
backend/
  requirements.txt
  ingest.py                 loads data into both stores
  search.py                 try retrieval from the command line
  routing_check.py          runs routing_cases.json, suggests a threshold
  eval.py                   runs the benchmark
  app/
    main.py                 FastAPI routes
    config.py               reads .env
    models.py               Pydantic schemas
    pipeline.py             runs and times the stages
    db/neo4j_client.py      AuraDB connection and Cypher
    db/chroma_client.py     collection, upsert, search
    retrieval/router.py     rule check, relevance check, fixed replies
    retrieval/keyword.py    BM25 index and search
    retrieval/anchors.py    vector search, rank fusion, anchor selection
    retrieval/expand.py     walk the graph
    retrieval/rank.py       score, trim, partition
    llm/embed.py            embedding API calls for nodes and queries
    llm/generate.py         prompt, streaming, citation check
    llm/providers.py        provider list, key check, model listing and filtering
    limits.py               usage limits for the default key
  tests/
frontend/
  vite.config.ts            proxies /api to port 8000
  src/
    App.tsx                 layout and shared state
    api/stream.ts           reads the SSE stream
    api/models.ts           loads providers and models
    types.ts                mirrors models.py
    components/             ChatPanel, Citations, InsightCards, GraphView,
                            ConceptNode, NodeDrawer, TelemetryBar, BenchmarkTab,
                            ModelSettings
```

## 3. Data

### `data/knowledge_base.json`

```json
{
  "nodes": [
    {
      "id": "pat-event-sourcing",
      "title": "Event Sourcing",
      "level": 2,
      "domain": "Data Engineering",
      "summary": "State is stored as an append-only sequence of events.",
      "description": "Longer explanation given to the LLM and shown in the drawer.",
      "tags": ["events", "audit log"],
      "aliases": ["event-sourced"]
    }
  ],
  "edges": [
    { "source": "pat-event-sourcing", "target": "trd-high-read-latency",
      "type": "CAUSES_TRADEOFF", "note": "Rebuilding state replays events." }
  ]
}
```

- ID prefixes by level: `dom-`, `pat-`, `cmp-`, `trd-`.
- Every non-domain node needs a `PART_OF` path to a domain.
- Each edge gets a `note` explaining why it exists, so the LLM can justify the link.

**The dataset in use** has 92 nodes (11 domains, 42 patterns, 23 components, 16 trade-offs) and 155 edges (86 `PART_OF`, 25 `DEPENDS_ON`, 20 `CAUSES_TRADEOFF`, 17 `MITIGATED_BY`, 7 `ALTERNATIVE_TO`). It is organized around cloud architecture patterns and pillars, so domains such as Reliability and Security sit at level 1. Things worth knowing:

- Every node has empty `tags`, so tags add nothing to embeddings or keyword search yet. BM25 will rely on titles, aliases and descriptions.
- Kafka, Consistent Hashing and Split-Brain have no nodes of their own. Kafka appears only in the text of the Message Broker node.
- Five names are shared by two nodes. Two are domain-versus-pattern clashes ("Resilience" and "Fault Tolerance" name both Reliability and the Fault Tolerance pattern), and "Observability" names a domain and a pattern; "Scalability" names two domains and "Metrics Logs Tracing" a component and a pattern.
- One node, Eventual Consistency and Query Read Lag, combines two ideas that a stricter model would keep apart (read latency and eventual consistency).

**Phase 3 rule for shared names:** an exact title or alias match returns every owner, but a level 1 domain match is demoted below a more specific (level 2 to 4) owner of the same name, so "resilience" anchors on the Fault Tolerance pattern rather than the broad Reliability domain. Domains still appear as parent context.

**Event Sourcing in this data:**

```
Event Sourcing ─DEPENDS_ON─────► Append-Only Event Store
Event Sourcing ─CAUSES_TRADEOFF─► Eventual Consistency and Query Read Lag ◄─CAUSES_TRADEOFF─ CQRS
Eventual Consistency and Query Read Lag ─MITIGATED_BY─► Materialized View
```

Read latency is therefore addressed by Materialized View in this dataset, and CQRS appears as a second pattern causing the same lag.

## 4. Ingestion: `backend/ingest.py`

```
python backend/ingest.py             validate, then update both stores
python backend/ingest.py --dry-run   validate only; no network calls
python backend/ingest.py --reset     wipe both stores first
```

1. Load the JSON and validate it (`app/kb.py`). **Errors stop everything before any write**: duplicate IDs, unknown edge endpoints, self-loops, duplicate edges, `ALTERNATIVE_TO` stored in both directions, `PART_OF` pointing to an equal or lower level, orphan nodes, and nodes with no `PART_OF` path to a domain. **Warnings** are printed but do not stop it: unusual trade-off edge directions, a domain name that matches no level 1 title, and names shared by several nodes.
2. Create a uniqueness constraint on `Concept.id`.
3. **Embed first, write second.** Work out which nodes are new or changed (a text hash is stored beside each vector) and embed only those. If the embedding API fails here, nothing has been written anywhere, even with `--reset`. Re-runs with no changes make no API calls.
4. In one Neo4j transaction: merge nodes, delete nodes no longer in the file, merge every edge (setting its note), and delete only the edges that are not in the file. A failure leaves the graph unchanged.
5. Upsert the vectors into ChromaDB (cosine distance, `node_id` as the ID) in chunks of 100, and remove vectors for nodes no longer in the file.
6. Read both stores back and confirm they hold the same IDs as the file, plus the expected number of relationships.

Checked live: removing one edge from the file deleted exactly that edge from AuraDB (155 to 154), and restoring it brought it back (155).

The file is the source of truth, so `--reset` is only needed after **changing the embedding model**. ChromaDB refuses a collection built with a different model until it is reset.

### Embeddings (`llm/embed.py`)

- Uses the Google Gen AI SDK (`google-genai`): `client.aio.models.embed_content(model=EMBEDDING_MODEL, contents=[...])` with `EMBEDDING_API_KEY` from `.env`, passed to the client explicitly. User keys are never used for embeddings.
- `Embedder.embed_documents` sends texts in batches (default 50) and keeps their order; `embed_query` embeds one question.
- Rate-limit and server errors (429, 5xx) are retried with a growing delay; a rejected key or unknown model fails at once with a readable message that never contains the key.
- `gemini-embedding-2` is multimodal: a plain list of strings is merged into **one** embedding. Each text is therefore wrapped in its own `types.Content`, and the code checks that the vector count equals the text count.
- Measured: 3072-dimension vectors, unit length. Sample similarities: an on-topic query scored 0.59–0.81 against related concepts and an off-topic one 0.50–0.56, so `RELEVANCE_THRESHOLD` will sit in a narrow band and needs real tuning in phase 3.
- **Measured on the real dataset (Gemini embedding, cosine similarity of the best match):** on-topic questions scored 0.78–0.83; off-topic ones ("meaning of life", "I feel sad today", "best pizza topping") scored 0.56–0.57. A starting `RELEVANCE_THRESHOLD` of about 0.68 would separate them with room on both sides; confirm with the full routing cases in phase 3.
- The embedding API's free tier returns HTTP 429 under bursts; the built-in retry handled it during testing.
- Not yet checked: whether `gemini-embedding-2` benefits from separate document and query modes. Test retrieval quality both ways once the dataset exists.
- The collection is created with `embedding_function=None`. Without that, Chroma attaches its own local model (it downloaded about 80 MB during testing) and would silently use it for any query that passes text. Now such a query raises an error instead.
- `Embedder.aclose()` closes the HTTP session; the FastAPI lifespan keeps one shared `Embedder` and closes it on shutdown. Timeouts and rate limits are both logged and retried with jittered backoff.
- **`task_type` is not used.** Measured on `gemini-embedding-2`, the vectors are identical (cosine 1.0) with `RETRIEVAL_QUERY`, `RETRIEVAL_DOCUMENT` or no task type, so it would change nothing.
- Documents and queries must use the same model. Startup fails with a clear message if `.env` and the collection metadata disagree.
- If the model supports separate "document" and "query" modes, set the matching one in each case.

## 5. Query pipeline

`pipeline.py` calls the stages below in order, times each, and yields events to the API.

### Stage 0: intent routing (`retrieval/router.py`)

**Rule check (before any API call)**

- Matches only when the **whole message** is a greeting, thanks, goodbye or "what can you do?". So "hi, what is CQRS?" continues to retrieval.
- A short list of self-harm or crisis phrases gets its own reply that encourages contacting local emergency services or someone trusted. These users should not receive a generic off-topic message.
- Replies are fixed text.

**Relevance check (after the two searches)**

A message is relevant if either is true:

- the best ChromaDB vector similarity is at least `RELEVANCE_THRESHOLD`, or
- the message contains a node title or alias as a whole word.

Otherwise the route is `off_topic`: a short, polite reply saying what WissenGraph covers, with an example question. This handles unrelated and emotional messages without calling Neo4j or the LLM.

- The check uses raw vector similarity, not the fused rank score, and not the BM25 score alone, because common words can produce keyword hits.
- The threshold depends on the embedding model. Tune it with `routing_cases.json`.
- Each question is handled on its own, without chat history. A follow-up such as "what about its drawbacks?" may be routed `off_topic`.

**Optional fallback (not built at first)**

Add it only if testing shows ambiguous messages slipping through. A small LLM call returns a Pydantic result (`is_system_design: bool`), only for scores close to the threshold. It is controlled by `ENABLE_INTENT_CHECK` (default `false`). If the call fails or times out, continue as `graph_rag`.

### Stage 1: hybrid anchors (`retrieval/keyword.py`, `retrieval/anchors.py`)

- Input: the question. Output: 3 anchors and the strongest text matches.
- **Vector search:** the question is embedded through the API; ChromaDB returns the top 8, with similarity = `1 - cosine distance`.
- **Keyword search:** BM25 (`rank-bm25`) over title, aliases, tags and description returns the top 8 with a score above zero. The index is built in memory at startup from `knowledge_base.json`; restart the API after re-ingesting.
- **Title and alias matches** are placed first in the keyword list.
- **Reciprocal Rank Fusion** merges the lists: `score = Σ 1 / (60 + rank)`. Scores are divided by the top score for ranking and display.
- The top 3 become anchors. The top 5 fused matches are **always included** in the prompt and subgraph, even if the graph walk does not reach them. They count toward the 12-node cap.
- If the embedding call fails, return an `error` event naming that stage.
- **Exact names are guaranteed a place (built in phase 3).** Nodes the message names by title or alias take up to 2 of the 3 anchor places and are always in the text-match set, so "Kafka" anchors on Message Broker even though its fused rank is low. A name that sits inside a longer matched name is dropped ("message queue broker" does not also match "message queue"). Names under 3 characters are ignored.

### Phase 3 results (built and checked live)

- **Code:** `retrieval/router.py`, `keyword.py`, `anchors.py`, `expand.py`, `rank.py`, plus `pipeline.py` (`run_retrieval`: routing and retrieval only; generation joins it in phase 4). `ChromaStore.search` returns `(node_id, similarity)`. The keyword index is built in `main.py`'s lifespan.
- **Tools:** `python backend/search.py "<question>"` prints the route, subgraph, insights and timings. `python backend/routing_check.py` runs `data/routing_cases.json` and reports the score bands.
- **`RELEVANCE_THRESHOLD`:** 34 routing cases, all routed as expected at 0.68. Off-topic and emotional messages scored up to 0.602; on-topic questions without a title match scored at least 0.755. The default 0.68 is built in, so `.env` can stay empty. Re-run `routing_check.py` after changing the embedding model or the dataset.
- **Sample question** (section 9) returns anchors Event Sourcing, Eventual Consistency and Query Read Lag, and Message Broker (via "Kafka"); primary nodes CQRS, Materialized View and Append-Only Event Store; parent domains as context. Retrieval took about 3 s, mostly the embedding call and the AuraDB round trip.
- **Context nodes** (parent domains) are added before neighbors when the 12-node cap is tight, and carry score 0.
- `NeighborInsight.connected_to` holds the **node id** of the primary node, so the UI can look up its title.
- Failures raise `StageError(stage, message)` (`embed`, `vector`, `graph`) for phase 4 to turn into the SSE `error` event. Driver messages are logged, never returned.

### Keeping the event loop free

FastAPI streams on a single event loop, so one blocking call would stall every open stream.

- Use async clients: Neo4j `AsyncGraphDatabase`, the Google SDK's `client.aio` for embeddings, and `litellm.acompletion` for answers.
- Run ChromaDB queries and BM25 scoring with `await asyncio.to_thread(...)`.
- Retry with `await asyncio.sleep`, never `time.sleep`.
- Stop the LLM stream when the browser disconnects.

### Stage 2: expansion (`retrieval/expand.py`)

Two Cypher queries. First, follow meaning-carrying edges in both directions:

```cypher
MATCH p = (a:Concept {id: $anchor_id})
      -[:DEPENDS_ON|CAUSES_TRADEOFF|MITIGATED_BY|ALTERNATIVE_TO*1..3]-
      (n:Concept)
RETURN [x IN nodes(p) | x.id] AS node_ids,
       [r IN relationships(p) |
          {source: startNode(r).id, target: endNode(r).id,
           type: type(r), note: r.note}] AS edges
ORDER BY length(p)
LIMIT $limit
```

Cypher cannot take the hop count as a parameter, so the code allows only `2` or `3` before inserting it into the query text. All user-derived values stay parameters.

Second, fetch parents:

```cypher
MATCH p = (n:Concept)-[:PART_OF*1..3]->(parent:Concept)
WHERE n.id IN $ids
RETURN p
```

`PART_OF` is followed **upward only**. Walking down from a domain would pull in its entire branch.

### Stage 3: ranking (`retrieval/rank.py`)

```
score(node) = max over paths of  anchor_score × 0.7^hops × product(edge weights)
```

| Edge | Starting weight |
|---|---|
| `CAUSES_TRADEOFF`, `MITIGATED_BY` | 1.0 |
| `DEPENDS_ON` | 0.9 |
| `ALTERNATIVE_TO` | 0.7 |

- An anchor's `anchor_score` is its normalized fusion score.
- **Primary (citation) nodes:** anchors and the best-scoring path nodes, up to 6.
- Strong text matches outside the primary set are kept with role `match`. They may appear unconnected in the graph.
- **Neighbor nodes:** direct neighbors of primary nodes that are not primary.
- Total is capped at 12, including parent context. Keep nodes connected: when adding a node, add the path that reaches it.
- Non-anchor scores are derived relevance scores, not probabilities. The UI labels them that way.

The weights, decay and caps are starting values kept in `config.py` and tuned with the benchmark.

### Stage 4: generation (`llm/generate.py`)

- One prompt merges both sources: each node (ID, level, title, description, and whether it was a text match) and each graph edge with its note.
- Instructions: use only this context, cite claims as `[node_id]`, and say when the context is insufficient.
- `litellm.acompletion(..., stream=True)` yields tokens.
- After streaming, a regular expression extracts the cited IDs. IDs outside the subgraph are excluded from citations and listed in `invalid_citations`.
- The backend builds the structured response from retrieval results. No second LLM call is needed.

### Phase 4 results (built and checked live)

- **Code:** `llm/generate.py` (prompt, `stream_tokens`, citation check), `limits.py` (`UsageLimiter`), `pipeline.run_query` (yields `retrieval`, `token`, `final` or `error`), and `POST /api/query` in `main.py`. Settings added: `LLM_TIMEOUT_SECONDS` (60) and `LLM_NUM_RETRIES` (1, only before the first token).
- **Checked with `curl` against the real stores and the default model:** `retrieval` first, then 100+ `token` events, then `final` with citations, `invalid_citations: []`, and all timings. Greetings, off-topic and crisis messages return one `token` and `final` with no `retrieval`.
- **Citations:** `[id]`, `[id1, id2]` and adjacent brackets are all read. Citations list the closest matches (anchor, primary, text match) plus anything else the answer cited from the subgraph; ids outside the subgraph go to `invalid_citations`.
- **Timing:** `first_token_ms` is measured from the moment the question arrives, so it includes retrieval. The reasoning model's pause before its first token is visible here (about 8 s in one run).
- **Limits:** per-minute per client address covers every request that reaches an API call; the daily total covers default-key answers. Greetings and other rule replies make no API call and are not counted. A refused request counts for nothing. Refusals are HTTP 429 with `Retry-After`, sent before the stream starts. The address is the direct connection's; behind a proxy, configure it to pass the real client address before relying on per-IP limits.
- **Errors:** a model failure after retrieval sends an `error` event with `stage: "llm"`, and the graph already shown stays valid. Messages are chosen by exception type, so a key can never appear in one. Closing the stream (browser disconnect) closes the provider stream.
- **Not yet:** the `X-LLM-API-Key` header returns 501 until phase 6.
- **Startup warm-up (`main.py`):** the AuraDB connection, the Chroma collection and the embedding client are opened in the background at startup, never failing it. The first query after a restart now has `graph_ms` about 150 (it was about 1,700, almost all connection setup) and `vector_ms` about 45.
- **Keepalives (`sse.py`):** a `: keepalive` comment is sent after 10 idle seconds (`SSE_KEEPALIVE_SECONDS`), so proxies do not close the stream during a reasoning pause. Closing the stream cancels the pending read and closes `run_query` and the provider stream immediately.
- **Prompt size:** parent-domain (`context`) nodes send their summary instead of the full description.
- **`LLM_REASONING_EFFORT`** (optional, off by default) is passed to the provider when set. One run each on the default Nemotron model: unset 7.2 s to first token, `low` 10.5 s, so it did not help there; free-tier timing is noisy. A faster default is more likely to come from a non-reasoning model in `DEFAULT_LLM_MODEL`.

### Model access (`llm/providers.py`, `limits.py`)

**Providers**

| Provider | LiteLLM prefix |
|---|---|
| OpenRouter | `openrouter/` |
| NVIDIA | `nvidia_nim/` |
| Anthropic (Claude) | `anthropic/` |
| OpenAI | `openai/` |

**Filling the dropdown**

1. The user picks a provider and pastes a key.
2. The backend checks the key with that provider and fetches its model list. Some model lists are public, so a successful listing alone does not prove the key works; use an authenticated check or a very small test call.
3. The list is filtered to the intersection of what the provider returns and the approved patterns in `model_catalog.json`.
4. The dropdown shows the matches, with the recommended model first.

Provider APIs do not rank models by quality, so "best reasoning model" is your curated choice in `model_catalog.json`. Fill it from current provider documentation during the build and update it as new models appear. If nothing matches, say so and keep the default mode available.

**Calling the model**

- `generate.py` receives `model` and `api_key` and passes both to each `litellm.acompletion` call.
- Never write a user's key to environment variables or global LiteLLM settings; concurrent users could end up sharing it.
- Use `drop_params=True`, since some reasoning models reject settings such as `temperature`.
- Reasoning models may pause before the first token. Show a "Thinking…" state, allow enough output tokens for reasoning plus the answer, and do not display raw reasoning text.
- If a user's key fails (invalid, no credit, rate limit), show the reason and offer to switch to the default. **Never switch silently.**

**Protecting user keys**

- Sent in the `X-LLM-API-Key` request header, never in a URL.
- Held in browser memory by default, so a page reload clears it. An opt-in "remember for this tab" uses `sessionStorage`.
- Never stored or logged by the server, and removed from error messages.
- The provider is chosen from a fixed list. Users cannot supply a custom API URL.
- A deployed app must use HTTPS. The interface states that the key passes through your server.

**Protecting your default key**

- It stays in the server's `.env` and is never sent to the browser.
- Limits: requests per minute per IP address, a daily total, maximum question length and maximum output tokens.
- When a limit is reached, ask the user to wait or add their own key.
- Set a spending limit in the provider's dashboard as well. The in-memory counters reset when the server restarts and cover a single server process.
- Embedding calls also use your key in both modes, so the per-IP limit applies to every query.

## 6. Schemas: `models.py`

| Model | Main fields |
|---|---|
| `QueryRequest` | `question`, `max_hops` (2 or 3), optional `provider` and `model` (the key travels in a header) |
| `ModelListRequest` | `provider` (the key travels in a header) |
| `ModelOption` | `id`, `label`, `recommended` |
| `Node` | `id`, `title`, `level`, `domain`, `summary`, `description`, `tags` |
| `Edge` | `source`, `target`, `type`, `note` |
| `Citation` | `node_id`, `title`, `level`, `score`, `cited_in_answer` |
| `NeighborInsight` | `node_id`, `title`, `relation`, `connected_to`, `summary` |
| `Subgraph` | `nodes` (each with `role`: anchor, primary, match, neighbor or context), `edges` |
| `Telemetry` | `route_ms`, `embed_ms`, `vector_ms`, `keyword_ms`, `graph_ms`, `rank_ms`, `first_token_ms`, `llm_ms`, `total_ms`; skipped stages are null |
| `GraphRAGResponse` | `route` (`graph_rag`, `small_talk` or `off_topic`), `model`, `key_source` (`default` or `user`; both null when no answer model ran), `answer`, `citations`, `neighbors`, `subgraph`, `telemetry`, `invalid_citations` |

## 7. API: `main.py`

`POST /api/query` returns `text/event-stream`:

```
event: retrieval
data: {"subgraph": {...}, "telemetry": {"embed_ms": 0, "vector_ms": 0, "graph_ms": 0, "rank_ms": 0}}

event: token
data: {"text": "Event Sourcing "}

event: final
data: { ...GraphRAGResponse... }

event: error
data: {"stage": "llm", "message": "Readable explanation"}
```

(The zeros are placeholders for measured values.)

Sending `retrieval` first lets the graph appear while the answer is still being written.

For `small_talk` and `off_topic`, there is no `retrieval` event: one `token` carries the fixed reply, then `final` has the `route` and empty citations, neighbors and subgraph.

**Key selection:** without a key header, the server uses its default model, and a request that sends `provider` or `model` is rejected. With a key header, `provider` and `model` are required and the model must pass the catalog filter.

The other routes are:

| Route | Purpose |
|---|---|
| `GET /api/providers` | Supported providers and the default model's display name |
| `POST /api/models` | Check a user's key and return the filtered models |
| `GET /api/health` | Service status |
| `GET /api/nodes/{id}` | Node details |
| `GET /api/benchmark` | Evaluation results |

## 8. Frontend

### Streaming (`api/stream.ts`)

The browser's `EventSource` supports only GET, so this file uses `fetch` with a POST body, reads the response stream, buffers partial chunks, splits on blank lines and dispatches each event. A new question aborts the previous request.

### State (`App.tsx`)

| Event | UI update |
|---|---|
| `retrieval` | Draw the graph, fill the first telemetry values |
| `token` | Append to the answer |
| `final` | Show citations, insight cards and full telemetry. For other routes, show only the reply and an empty graph panel |
| `error` | Show the message and keep what already arrived |

### Layout

- **Top:** telemetry bar and benchmark tab.
- **Left:** question box, streaming answer, citation badges, related insight cards.
- **Right:** React Flow canvas and node detail drawer.

### Model settings (`ModelSettings.tsx`)

- The app works immediately in default mode; no setup screen.
- A header button shows the current model and opens settings: provider, key field (masked), "Load models", model dropdown, and "Use default".
- Changing provider or key clears the model list.

### React Flow graph (`GraphView.tsx`)

- Package: `@xyflow/react` (React Flow).
- `ConceptNode.tsx` is a custom node showing title and level, with one color per level and a stronger outline on anchors.
- Edges are labeled with the relationship type and have arrowheads.
- The `dagre` library calculates positions only; React Flow handles drawing, pan, zoom and clicks.
- Clicking a node or citation badge opens `NodeDrawer`, which shows the definition, incoming and outgoing edges, and the node's role in the answer.

## 9. One question, end to end

Question: *"If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?"*

This is the expected behavior, to be confirmed once built. It is based on the dataset and on live checks: "Event Sourcing" returned Event Sourcing (similarity 0.83) first, and Event Sourcing reaches CQRS and Materialized View within 2 hops.

1. **Routing:** not small talk; "Event Sourcing" is a title match, so the route is `graph_rag`.
2. **Anchors:** Event Sourcing by title, plus close concepts such as Eventual Consistency and Query Read Lag, and Message Broker (the only node mentioning Kafka).
3. **Expansion:** reaches Append-Only Event Store and Eventual Consistency and Query Read Lag (1 hop), then CQRS and Materialized View (2 hops), plus parent domains.
4. **Ranking:** those form the citation set; other patterns that share the trade-off appear as neighbors. The answer should say that Kafka has no node of its own.
5. **Stream:** `retrieval` draws the graph, tokens explain the chain, `final` adds citations and timings.

## 10. Evaluation: `eval.py`

Each entry in `eval_questions.json`:

```json
{
  "id": "q01",
  "question": "...",
  "expected_nodes": ["pat-event-sourcing", "trd-high-read-latency", "pat-cqrs"],
  "expected_edges": [
    ["pat-event-sourcing", "CAUSES_TRADEOFF", "trd-high-read-latency"],
    ["trd-high-read-latency", "MITIGATED_BY", "pat-cqrs"]
  ]
}
```

- Runs retrieval only by default: no answer-model calls, but each question still uses one embedding API call.
- Reports Precision@5, Recall@5, multi-hop accuracy and median stage latency.
- A `--with-llm` flag adds generation latency and citation validity.
- Reports **routing accuracy** from `routing_cases.json`, which mixes in-scope questions, greetings, off-topic and emotional messages, and mixed ones such as "hi, what is CQRS?". It lists wrongly blocked questions separately.
- Writes `data/benchmark_results.json`, which `/api/benchmark` serves.
- Precision@5 is capped below 1.0 when a question expects fewer than five nodes, so read it with recall.
- Write expected answers before tuning weights. With only 15 questions, tuned scores overstate how well the system handles new questions.

## 11. Build phases

| # | Phase | Work | Done when |
|---|---|---|---|
| 1 | Foundation | Folders, `.env.example`, `.gitignore`, requirements, config, models, AuraDB connection, health route | The health check reaches AuraDB |
| 2 | Data | Dataset, validation, embedding calls, `ingest.py` | Both stores hold the same IDs; rerun adds no duplicates |
| 3 | Retrieval | Intent routing, BM25, fusion, expansion, ranking, unit tests | The sample question returns the chain in section 9; greetings and off-topic messages are routed away |
| 4 | Answers | Prompt, async LiteLLM streaming with the default key, pipeline, SSE route, usage limits | `curl` shows `retrieval`, `token`, `final` in order |
| 5 | Interface | Vite app, stream reader, panels, React Flow graph, drawer | A question produces a cited answer and graph in the browser |
| 6 | Own key | Providers, model catalog, key check, settings panel | A user key lists filtered models and answers with the chosen one |
| 7 | Benchmark | 15 questions, `eval.py`, benchmark tab | Metrics appear in the UI |
| 8 | Finish | Error states, tests, README update | Setup from a clean clone works |

Phases 1–5 give a working demo on the default key. Phases 6–8 complete the full scope. Build in order: each phase can be checked before the next depends on it.

## 12. Testing

| Area | Check |
|---|---|
| Data | Validator rejects broken edges and orphan nodes |
| Routing | Greeting, mixed greeting and question, off-topic, emotional and crisis messages get the expected route or reply; no LLM or Neo4j call outside `graph_rag` |
| Retrieval | Known questions return expected nodes; fusion order; hop limit and 12-node cap hold |
| Model access | Default mode works with no input; filtering with mocked provider lists; invalid key gives a clear error; keys absent from logs and responses; concurrent users never share a key; limits trigger |
| Concurrency | A second request keeps streaming while the first is in progress |
| Generation | Citation extraction with a mocked LLM, including unknown IDs |
| API | Event order; error event when Neo4j or the LLM is unavailable |
| UI | Manual run in the browser: streaming, graph, drawer, errors |

## 13. Risks

| Risk | Response |
|---|---|
| Weak or inaccurate dataset | Review every edge and its note before tuning |
| Graph expansion pulls in unrelated nodes | Upward-only `PART_OF`, hop limit, ranking, node cap |
| Relevance threshold blocks real questions or lets unrelated ones through | Tune with routing cases; title match override; optional intent check |
| AuraDB certificate not trusted by the OS store | The client verifies against the `certifi` CA bundle (done in phase 1) |
| LLM rate limits or outage | Readable error event; graph still displays; change `DEFAULT_LLM_MODEL` in `.env`, or the user adds a key |
| Heavy use drains your default key | Usage limits plus a provider spending limit; check that the provider's terms allow serving other users with your key |
| A user's key is exposed | Header only, no storage or logging, HTTPS |
| Model catalog goes out of date | Intersect with the live list; review the catalog before releases |
| Embedding API rate limits or outage | Batch and retry at ingestion; readable error at query time (no retrieval without it) |
| AuraDB Free paused or unreachable | Health check says so; resume the instance in the Aura console, ideally before any demo |
| API keys or database password leak | Keep them only in `.env`, which `.gitignore` excludes |
| OneDrive syncing slows or locks `node_modules`, `.venv`, `.chroma` | Exclude from sync or move the project outside OneDrive if errors appear |

## 14. What you need to provide

- An AuraDB Free instance and its downloaded credentials file (phase 1).
- An embedding model name and API key (phase 2).
- Your default answer model name and API key (phase 4).
- Your usage limits for the default key (phase 4).

All of it goes in `.env`:

```
NEO4J_URI=neo4j+s://<instance-id>.databases.neo4j.io
NEO4J_USERNAME=<from the credentials file>
NEO4J_PASSWORD=<from the credentials file>
NEO4J_DATABASE=<from the credentials file>
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_API_KEY=<your Gemini API key>
DEFAULT_LLM_MODEL=openrouter/<model-id>
DEFAULT_LLM_API_KEY=<your OpenRouter key>
RATE_LIMIT_PER_MINUTE=<per IP address>
DAILY_REQUEST_LIMIT=<total on your key>
MAX_QUESTION_CHARS=<limit>
MAX_OUTPUT_TOKENS=<limit>
RELEVANCE_THRESHOLD=<set during tuning>
ENABLE_INTENT_CHECK=false
```

The default answer model runs through **OpenRouter**. The model name carries the LiteLLM prefix (`openrouter/...`). Users' own keys are never placed in `.env`. Check Neo4j's documentation for current free-tier limits.

**Default model caveats**

- The key is on OpenRouter's **free tier with no credits**, so only models whose id ends in `:free` work. They have tight request limits and can be rate-limited upstream; one free Gemma model returned HTTP 429 during testing.
- The default is `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`. It answered a sample question in about 3 seconds. The larger `nemotron-3-ultra-550b-a55b:free` was far slower (about 20 seconds), and `nemotron-3.5-lightning:free` spent a 400-token budget entirely on reasoning and returned no text.
- Reasoning models spend output tokens on thinking, so keep `MAX_OUTPUT_TOKENS` generous.
- Adding credits to OpenRouter unlocks paid models and higher limits with no code change.
- Unlike a local gateway, this works from any host, so deployment needs no extra service.
