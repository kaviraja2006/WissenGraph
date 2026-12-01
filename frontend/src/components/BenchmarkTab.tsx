import { EDGE_LABEL, type BenchmarkQuestion, type BenchmarkResults } from "../types";
import { ms } from "./format";

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const slug = (id: string) => id.replace(/^(dom|pat|cmp|trd)-/, "");

function Metric({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="metric">
      <div className="eyebrow">{label}</div>
      <div className="metric-value">{value}</div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}

function QuestionRow({ q }: { q: BenchmarkQuestion }) {
  const retrieved = new Set(q.retrieved_nodes);
  const expected = new Set(q.expected_nodes);
  return (
    <details className="bq">
      <summary>
        <span className="bq-id">{q.id}</span>
        <span className="bq-text">{q.question}</span>
        <span className={`bq-flag ${q.missed_nodes.length || !q.chain_complete ? "miss" : "ok"}`}>
          {q.missed_nodes.length || !q.chain_complete ? "gaps" : "complete"}
        </span>
        <span className="bq-num">R {pct(q.recall)}</span>
        <span className="bq-num">{q.edges_found}/{q.expected_edges.length} edges</span>
      </summary>
      <div className="bq-body">
        <div className="eyebrow">Expected nodes</div>
        <div className="badges" style={{ margin: "8px 0 14px" }}>
          {q.expected_nodes.map((n) => (
            <span key={n} className={`bchip ${retrieved.has(n) ? "hit" : "miss"}`}>{retrieved.has(n) ? "✓" : "✕"} {slug(n)}</span>
          ))}
        </div>
        <div className="eyebrow">Retrieved, in rank order (expected ones are highlighted)</div>
        <div className="badges" style={{ margin: "8px 0 14px" }}>
          {q.retrieved_nodes.map((n, i) => (
            <span key={n} className={`bchip ${expected.has(n) ? "hit" : "extra"}`}>{i + 1}. {slug(n)}</span>
          ))}
        </div>
        <div className="eyebrow">Expected edges (found anywhere in the subgraph)</div>
        <ul className="bedges">
          {q.expected_edges.map((e) => (
            <li key={`${e.source}${e.type}${e.target}`} className={e.found ? "hit" : "miss"}>
              {e.found ? "✓" : "✕"} {slug(e.source)} <b>{EDGE_LABEL[e.type]}</b> {slug(e.target)}
            </li>
          ))}
        </ul>
        <div className="note">
          Precision@5 {pct(q.precision)} (ceiling {pct(q.max_precision)} for this question)
          {q.missed_nodes.length > 0 && <> · outside the top 5: {q.missed_nodes.map(slug).join(", ")}</>}
        </div>
      </div>
    </details>
  );
}

interface Props {
  data: BenchmarkResults | null; error: string | null; loading: boolean; onRefresh: () => void;
}

export default function BenchmarkTab({ data, error, loading, onRefresh }: Props) {
  if (!data) {
    return (
      <div className="bench">
        {error
          ? <><div className="error-box" role="alert">{error}</div><button type="button" className="btn ghost" style={{ marginTop: 12 }} onClick={onRefresh}>Try again</button></>
          : <div className="thinking"><span className="dots"><span /><span /><span /></span>Loading results…</div>}
      </div>
    );
  }

  const r = data.retrieval;
  const lat = data.latency_ms;
  return (
    <div className="bench">
      <div className="eyebrow">Benchmark · {r.questions} questions · {data.config.max_hops} hops</div>
      <h1 className="bench-title">How well does it <span className="serif">find the chain?</span></h1>
      <p className="note" style={{ maxWidth: "70ch" }}>
        Expected nodes and edges were written from the knowledge graph before any tuning. With only {r.questions} questions, treat the scores as a sanity check, not a promise about new questions. Run <code>python backend/eval.py</code> to refresh · last run {new Date(data.generated_at).toLocaleString()}.
      </p>
      <div className="bench-actions">
        <button type="button" className="btn ghost" onClick={onRefresh} disabled={loading}>{loading ? "Refreshing…" : "Reload results"}</button>
        {error && <span className="note" role="alert">{error}</span>}
      </div>

      <div className="metrics">
        <Metric label="Precision@5" value={pct(r.precision_at_5)} note={`ceiling ${pct(r.max_precision_at_5)}: some questions expect fewer than 5 nodes`} />
        <Metric label="Recall@5" value={pct(r.recall_at_5)} note="expected nodes found in the top 5" />
        <Metric label="Multi-hop accuracy" value={pct(r.multi_hop_accuracy)} note={`full chain present, ${r.multi_hop_questions} chains`} />
        <Metric label="Edge recall" value={pct(r.edge_recall)} />
        <Metric label="Routing" value={pct(data.routing.accuracy)} note={`${data.routing.correct}/${data.routing.total} messages; ${data.routing.wrongly_blocked.length} in-scope turned away`} />
        <Metric label="Median latency" value={ms(lat.total_ms) ?? "–"} note={`embed ${ms(lat.embed_ms) ?? "–"} · graph ${ms(lat.graph_ms) ?? "–"} · rank ${ms(lat.rank_ms) ?? "–"}`} />
      </div>

      {data.llm && (
        <section className="section">
          <h2 className="eyebrow">Answer generation · {data.llm.model}</h2>
          <div className="metrics">
            <Metric label="Invalid citations" value={pct(data.llm.invalid_citation_rate)} note={`${data.llm.invalid_citations} of ${data.llm.citations_total} cited ids`} />
            <Metric label="Median first token" value={ms(data.llm.median_first_token_ms) ?? "–"} />
            <Metric label="Median generation" value={ms(data.llm.median_llm_ms) ?? "–"} />
            <Metric label="Answered" value={`${data.llm.answered}/${r.questions}`} />
          </div>
        </section>
      )}

      <section className="section">
        <h2 className="eyebrow">Questions</h2>
        {data.questions.map((q) => <QuestionRow key={q.id} q={q} />)}
      </section>

      {data.routing.failures.length > 0 && (
        <section className="section">
          <h2 className="eyebrow">Routing misses</h2>
          <ul className="bedges">
            {data.routing.failures.map((f) => <li key={f.message} className="miss">✕ “{f.message}”: expected {f.expected}, got {f.got}</li>)}
          </ul>
        </section>
      )}
    </div>
  );
}
