import { memo, useEffect, useMemo, type CSSProperties } from "react";
import { EDGE_LABEL, type Citation, type Subgraph, type SubgraphNode } from "../types";
import { levelColor, levelName } from "./format";

const ROLE_TEXT = {
  anchor: "Entry point: the closest match to your question",
  primary: "Key concept reached from the entry points",
  match: "Strong text match for your question",
  neighbor: "Related concept connected to the answer",
  context: "Parent concept that gives context",
} as const;

function NodeDrawer({ node, subgraph, citation, onSelect, onClose }: {
  node: SubgraphNode; subgraph: Subgraph; citation?: Citation;
  onSelect: (id: string) => void; onClose: () => void;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const titles = useMemo(() => new Map(subgraph.nodes.map((n) => [n.id, n.title])), [subgraph]);
  const outgoing = subgraph.edges.filter((e) => e.source === node.id);
  const incoming = subgraph.edges.filter((e) => e.target === node.id);
  const color = levelColor(node.level);

  return (
    <aside className="drawer" aria-label={`Details for ${node.title}`} style={{ "--c": color } as CSSProperties}>
      <button className="close" onClick={onClose} aria-label="Close details">✕</button>
      <div className="eyebrow" style={{ color }}>L{node.level} · {levelName(node.level)} · {node.domain}</div>
      <h2>{node.title}</h2>
      <p className="note">
        {ROLE_TEXT[node.role]}
        {citation?.cited_in_answer ? " · cited in the answer" : ""} · relevance {(node.score * 100).toFixed(0)}%
      </p>

      <h4 className="eyebrow">Definition</h4>
      <p>{node.description}</p>

      {outgoing.length > 0 && (
        <>
          <h4 className="eyebrow">Outgoing</h4>
          {outgoing.map((e) => (
            <button key={`o${e.type}${e.target}`} className="edge-row" onClick={() => onSelect(e.target)}>
              <b>{EDGE_LABEL[e.type]}</b> → {titles.get(e.target) ?? e.target}
              <span className="note">{e.note}</span>
            </button>
          ))}
        </>
      )}
      {incoming.length > 0 && (
        <>
          <h4 className="eyebrow">Incoming</h4>
          {incoming.map((e) => (
            <button key={`i${e.type}${e.source}`} className="edge-row" onClick={() => onSelect(e.source)}>
              {titles.get(e.source) ?? e.source} → <b>{EDGE_LABEL[e.type]}</b>
              <span className="note">{e.note}</span>
            </button>
          ))}
        </>
      )}
      {node.tags.length > 0 && (
        <>
          <h4 className="eyebrow">Tags</h4>
          <div className="tags">{node.tags.map((t) => <span className="tag" key={t}>{t}</span>)}</div>
        </>
      )}
    </aside>
  );
}

export default memo(NodeDrawer);
