import { apiUrl } from "./base";
export interface Health {
  status: "ok" | "degraded";
  neo4j: { status: string; detail: string | null };
  chromadb: { status: string; detail: string | null };
}

/** What the banner should say, or null when everything is fine. Never throws. */
export async function checkHealth(signal?: AbortSignal): Promise<string | null> {
  let res: Response;
  try {
    res = await fetch(apiUrl("/api/health"), { signal });
  } catch {
    if (signal?.aborted) return null;
    return "The server is not reachable. Start the backend (uvicorn app.main:app --app-dir backend) and check again.";
  }
  // A proxy in front of a stopped backend answers 500, 502 or 504 instead of failing the request.
  if (!res.ok && res.status !== 503) {
    return "The server is not reachable or returned an error. Start the backend (uvicorn app.main:app --app-dir backend), check its log, then check again.";
  }
  try {
    const h: Health = await res.json();
    if (h.status === "ok") return null;
    const parts = [
      h.neo4j.status !== "ok" ? `Graph database: ${h.neo4j.detail ?? h.neo4j.status}` : null,
      h.chromadb.status !== "ok" ? `Vector index: ${h.chromadb.detail ?? h.chromadb.status}` : null,
    ].filter(Boolean);
    return `Some services are not ready. ${parts.join(". ")}.`;
  } catch {
    return "The server's status could not be read.";
  }
}
