import { memo, useMemo, useState, type FormEvent, type KeyboardEvent } from "react";
import type { Level, SubgraphNode } from "../types";
import { Answer } from "./format";

const MAX_QUESTION_CHARS = 1000; // keep in sync with MAX_QUESTION_CHARS on the server

const EXAMPLES = [
  "If we adopt Event Sourcing with Kafka, what consistency trade-offs occur and which pattern resolves read latency?",
  "How does a Circuit Breaker prevent cascading failures?",
  "Saga Pattern or Two-Phase Commit for a payment workflow?",
];

export type Phase = "searching" | "thinking" | "streaming" | "done";

export interface Turn {
  question: string; answer: string; phase: Phase; error: { stage: string; message: string } | null;
  invalidCitations: string[]; ownKey: boolean; // asked with the user's own key
}

export const isBusy = (t: Turn | null) => !!t && t.phase !== "done";

/** Scrollable conversation area: hero, echoed question and the streaming answer. */
export function ChatBody({ turn, nodes, onAsk, onCite, onUseDefault }: {
  turn: Turn | null; nodes: SubgraphNode[]; onAsk: (q: string) => void; onCite: (id: string) => void;
  onUseDefault: () => void;
}) {
  const known = useMemo(() => new Map<string, Level>(nodes.map((n) => [n.id, n.level])), [nodes]);
  const busy = isBusy(turn);

  return (
    <>
      {!turn && (
        <div className="hero">
          <div className="eyebrow">System design · GraphRAG</div>
          <h1>Questions that connect <span className="serif">patterns, trade-offs, &amp; remedies.</span></h1>
          <p>Ask about distributed systems. WissenGraph walks the knowledge graph from the best-matching concepts and shows the reasoning path it used.</p>
          <div className="chips">
            {EXAMPLES.map((q) => <button key={q} className="chip-q" onClick={() => onAsk(q)}>{q}</button>)}
          </div>
        </div>
      )}

      {turn && (
        <div>
          <p className="question-echo">{turn.question}</p>
          <div className="answer" style={{ marginTop: 16 }} aria-live="polite">
            {turn.answer ? (
              <><Answer text={turn.answer} known={known} onCite={onCite} />{turn.phase === "streaming" && <span className="cursor" />}</>
            ) : busy && !turn.error ? (
              <div className="thinking">
                <span className="dots"><span /><span /><span /></span>
                {turn.phase === "searching" ? "Searching the graph…" : "Thinking…"}
              </div>
            ) : null}
            {turn.error && (
              <div className="error-box" role="alert">
                <b>{turn.error.stage === "request" ? "Request failed" : `Problem in the ${turn.error.stage} step`}.</b>{" "}
                {turn.error.message}
                {turn.answer || nodes.length ? " What arrived before the error is still shown." : ""}
                {turn.ownKey && (
                  <div style={{ marginTop: 10 }}>
                    <button className="btn ghost" onClick={onUseDefault}>Switch to the default model</button>
                    <span className="note" style={{ marginLeft: 10 }}>Nothing switches until you choose it.</span>
                  </div>
                )}
              </div>
            )}
            {!busy && turn.invalidCitations.length > 0 && (
              <p className="note">The model cited {turn.invalidCitations.length} concept{turn.invalidCitations.length > 1 ? "s" : ""} that were not in the retrieved graph (struck through).</p>
            )}
          </div>
        </div>
      )}
    </>
  );
}

/** The question box, pinned to the bottom of the left panel. Owns its own text state so typing
 *  never re-renders the answer. */
export const ChatInput = memo(function ChatInput({ busy, maxHops, onMaxHops, onAsk, onStop }: {
  busy: boolean; maxHops: 2 | 3; onMaxHops: (h: 2 | 3) => void; onAsk: (q: string) => void; onStop: () => void;
}) {
  const [text, setText] = useState("");

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const q = text.trim();
    if (!q || busy) return;
    onAsk(q);
    setText("");
  };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
  };

  return (
    <form className="ask" onSubmit={submit}>
      <textarea value={text} onChange={(e) => setText(e.target.value)} onKeyDown={onKey} rows={2}
        placeholder="Ask a system design question…" aria-label="Your question" maxLength={MAX_QUESTION_CHARS} />
      {text.length >= MAX_QUESTION_CHARS * 0.8 && (
        <div className={`note${text.length >= MAX_QUESTION_CHARS ? " over" : ""}`} aria-live="polite">
          {text.length} / {MAX_QUESTION_CHARS} characters
        </div>
      )}
      <div className="ask-row">
        <div className="hops">
          Depth
          <div className="seg" role="group" aria-label="Graph hops">
            {([2, 3] as const).map((h) => (
              <button type="button" key={h} aria-pressed={maxHops === h} onClick={() => onMaxHops(h)}>{h} hops</button>
            ))}
          </div>
        </div>
        {busy
          ? <button type="button" className="btn ghost" onClick={onStop}>Stop</button>
          : <button type="submit" className="btn" disabled={!text.trim()}>Ask ↗</button>}
      </div>
    </form>
  );
});
