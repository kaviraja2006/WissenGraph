import type { CSSProperties } from "react";
import type { Citation } from "../types";
import { levelColor, levelName } from "./format";

export default function Citations({ citations, onSelect }: { citations: Citation[]; onSelect: (id: string) => void }) {
  if (!citations.length) return null;
  return (
    <section className="section">
      <h2 className="eyebrow">Sources</h2>
      <div className="badges">
        {citations.map((c) => (
          <button key={c.node_id} className={`badge${c.cited_in_answer ? " cited" : ""}`}
            style={{ "--c": levelColor(c.level) } as CSSProperties} onClick={() => onSelect(c.node_id)}
            title={`${levelName(c.level)} · relevance ${(c.score * 100).toFixed(0)}%${c.cited_in_answer ? " · cited in the answer" : ""}`}>
            <span className="dot" />{c.title}<small>{(c.score * 100).toFixed(0)}%</small>
          </button>
        ))}
      </div>
    </section>
  );
}
