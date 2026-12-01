import { EDGE_LABEL, type NeighborInsight } from "../types";

export default function InsightCards({ neighbors, onSelect }: { neighbors: NeighborInsight[]; onSelect: (id: string) => void }) {
  if (!neighbors.length) return null;
  return (
    <section className="section">
      <h2 className="eyebrow">Related insights</h2>
      <div className="cards">
        {neighbors.map((n) => (
          <button key={`${n.node_id}-${n.connected_to}-${n.relation}`} className="card" onClick={() => onSelect(n.node_id)}>
            <div className="rel"><b>{EDGE_LABEL[n.relation]}</b> · {n.connected_to}</div>
            <h3>{n.title}</h3>
            <p>{n.summary}</p>
          </button>
        ))}
      </div>
    </section>
  );
}
