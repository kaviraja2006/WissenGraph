import { afterEach, describe, expect, it, vi } from "vitest";
import { streamQuery } from "./stream";
import type { StreamEvent } from "../types";

const enc = new TextEncoder();

/** A fetch response whose body delivers exactly these chunks, one read each. */
function respond(chunks: (string | Uint8Array)[], init: ResponseInit = { status: 200 }, onCancel?: () => void) {
  let i = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < chunks.length) {
        const c = chunks[i++];
        controller.enqueue(typeof c === "string" ? enc.encode(c) : c);
      } else controller.close();
    },
    cancel: onCancel,
  });
  return new Response(body, init);
}

function mockFetch(res: Response) {
  const fn = vi.fn().mockResolvedValue(res);
  vi.stubGlobal("fetch", fn);
  return fn;
}

async function collect(llm: Parameters<typeof streamQuery>[3] = null): Promise<StreamEvent[]> {
  const out: StreamEvent[] = [];
  for await (const ev of streamQuery("q", 2, new AbortController().signal, llm)) out.push(ev);
  return out;
}

afterEach(() => vi.unstubAllGlobals());

describe("streamQuery", () => {
  it("parses events even when chunks split them anywhere", async () => {
    const full = 'event: token\ndata: {"text":"Hel"}\n\nevent: token\ndata: {"text":"lo"}\n\nevent: final\ndata: {"route":"graph_rag"}\n\n';
    mockFetch(respond([...full].map((c) => c))); // one character per chunk
    const events = await collect();
    expect(events.map((e) => e.event)).toEqual(["token", "token", "final"]);
    expect(events[0]).toEqual({ event: "token", data: { text: "Hel" } });
  });

  it("keeps a multi-byte character that is split across chunks", async () => {
    const bytes = enc.encode('event: token\ndata: {"text":"café ✓"}\n\n');
    const cut = bytes.indexOf(0xc3) + 1; // between the two bytes of "é"
    mockFetch(respond([bytes.slice(0, cut), bytes.slice(cut)]));
    const [ev] = await collect();
    expect(ev).toEqual({ event: "token", data: { text: "café ✓" } });
  });

  it("handles CRLF line endings, including a CR and LF in different chunks", async () => {
    mockFetch(respond(['event: token\r\ndata: {"text":"a"}\r', '\n\r', '\nevent: token\r\ndata: {"text":"b"}\r\n\r\n']));
    const events = await collect();
    expect(events.map((e) => (e as { data: { text: string } }).data.text)).toEqual(["a", "b"]);
  });

  it("ignores keepalive comments and blank blocks", async () => {
    mockFetch(respond([': keepalive\n\n', 'event: token\ndata: {"text":"x"}\n\n', ': keepalive\n\n']));
    expect((await collect()).length).toBe(1);
  });

  it("delivers a last event that arrives without the closing blank line", async () => {
    mockFetch(respond(['event: final\ndata: {"route":"small_talk"}']));
    expect((await collect())[0].event).toBe("final");
  });

  it("skips a block whose data is not JSON instead of failing the stream", async () => {
    mockFetch(respond(['event: token\ndata: {oops\n\n', 'event: token\ndata: {"text":"ok"}\n\n']));
    const events = await collect();
    expect(events).toEqual([{ event: "token", data: { text: "ok" } }]);
  });

  it("turns an HTTP error into an error event with the server's message", async () => {
    mockFetch(new Response(JSON.stringify({ detail: "Too many requests. Please wait 12 seconds." }), { status: 429 }));
    expect(await collect()).toEqual([
      { event: "error", data: { stage: "request", message: "Too many requests. Please wait 12 seconds." } },
    ]);
  });

  it("reads the first message of a validation error list", async () => {
    mockFetch(new Response(JSON.stringify({ detail: [{ msg: "String should have at least 1 character" }] }), { status: 422 }));
    const [ev] = await collect();
    expect(ev.event === "error" && ev.data.message).toBe("String should have at least 1 character");
  });

  it("says the server is unreachable when a proxy answers for a stopped backend", async () => {
    mockFetch(new Response("<html>bad gateway</html>", { status: 502 }));
    const [ev] = await collect();
    expect(ev.event === "error" && ev.data.message).toBe("Could not reach the server. Is the backend running?");
  });

  it("falls back to a generic message for other non-JSON errors", async () => {
    mockFetch(new Response("teapot", { status: 418 }));
    const [ev] = await collect();
    expect(ev.event === "error" && ev.data.message).toBe("The server returned an error (418).");
  });

  it("sends the user's key only in a header, never in the URL or body, and only when set", async () => {
    const fn = mockFetch(respond([]));
    await collect({ provider: "openai", model: "gpt-5", apiKey: "sk-secret" });
    const [url, init] = fn.mock.calls[0];
    expect(url).toBe("/api/query");
    expect(init.headers["X-LLM-API-Key"]).toBe("sk-secret");
    expect(init.body).not.toContain("sk-secret");
    expect(JSON.parse(init.body)).toMatchObject({ provider: "openai", model: "gpt-5" });

    const fn2 = mockFetch(respond([]));
    await collect(null);
    const [, init2] = fn2.mock.calls[0];
    expect(init2.headers["X-LLM-API-Key"]).toBeUndefined();
    expect(JSON.parse(init2.body)).toEqual({ question: "q", max_hops: 2 });
  });

  it("cancels the response body when the consumer stops early", async () => {
    const cancelled = vi.fn();
    mockFetch(respond(['event: token\ndata: {"text":"a"}\n\n', 'event: token\ndata: {"text":"b"}\n\n'], { status: 200 }, cancelled));
    for await (const ev of streamQuery("q", 2, new AbortController().signal)) {
      expect(ev.event).toBe("token");
      break; // the user pressed Stop
    }
    expect(cancelled).toHaveBeenCalled();
  });
});
