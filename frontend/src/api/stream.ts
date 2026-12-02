import { apiUrl } from "./base";
import type { LlmChoice, StreamEvent } from "../types";

/** POST a question and yield the SSE events. EventSource is GET-only, so this reads the fetch
 *  body, buffers partial chunks and splits on blank lines. Comment lines (keepalives) are skipped. */
export async function* streamQuery(
  question: string, maxHops: 2 | 3, signal: AbortSignal, llm: LlmChoice | null = null,
): AsyncGenerator<StreamEvent> {
  const res = await fetch(apiUrl("/api/query"), {
    method: "POST", signal,
    // The key travels in a header, never in the URL or body. Only sent when the user chose their own.
    headers: { "Content-Type": "application/json", ...(llm ? { "X-LLM-API-Key": llm.apiKey } : {}) },
    body: JSON.stringify({ question, max_hops: maxHops, ...(llm ? { provider: llm.provider, model: llm.model } : {}) }),
  });
  if (!res.ok || !res.body) {
    let message = `The server returned an error (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) message = body.detail[0].msg;
    } catch {
      // No JSON body: a proxy answering for a server that is down (500, 502, 504).
      if ([500, 502, 504].includes(res.status)) message = "Could not reach the server. Is the backend running?";
    }
    yield { event: "error", data: { stage: "request", message } };
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let carryCR = false; // a "\r" ended the last chunk; it may be half of a "\r\n"
  let finished = false;

  const normalize = (chunk: string): string => {
    if (carryCR) { chunk = "\r" + chunk; carryCR = false; }
    if (chunk.endsWith("\r")) { carryCR = true; chunk = chunk.slice(0, -1); }
    return chunk.replace(/\r\n?/g, "\n");
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      let text = done ? decoder.decode() : decoder.decode(value, { stream: true });
      if (done && carryCR) { text += "\r"; carryCR = false; }
      buffer += normalize(text);
      let cut: number;
      while ((cut = buffer.indexOf("\n\n")) !== -1) {
        const parsed = parseBlock(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
        if (parsed) yield parsed;
      }
      if (done) {
        finished = true;
        if (buffer.trim()) { // the stream ended without a final blank line
          const parsed = parseBlock(buffer);
          if (parsed) yield parsed;
        }
        break;
      }
    }
  } finally {
    // Early exit (new question, Stop, error): cancel the body so the server stops generating.
    if (!finished) await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

function parseBlock(block: string): StreamEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length) return null;
  try { return { event, data: JSON.parse(data.join("\n")) } as StreamEvent; } catch { return null; }
}
