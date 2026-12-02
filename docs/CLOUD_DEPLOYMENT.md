# Cloud deployment (optional, not needed for the local run)

These notes describe the hosted setup: Neo4j AuraDB Free, Gemini embeddings (`EMBEDDING_MODEL` without the `local/` prefix, with the vector cache `data/kb_embeddings.json`), a Render web service for the API and a Netlify site for the web app. The main [README](../README.md) covers the fully local setup with Docker.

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
