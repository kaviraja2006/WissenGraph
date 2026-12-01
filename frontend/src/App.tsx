import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchBenchmark } from "./api/benchmark";
import { checkHealth } from "./api/health";
import { fetchProviders } from "./api/models";
import { streamQuery } from "./api/stream";
import { ChatBody, ChatInput, isBusy, type Turn } from "./components/ChatPanel";
import Citations from "./components/Citations";
import ErrorBoundary from "./components/ErrorBoundary";
import InsightCards from "./components/InsightCards";
import ModelSettings from "./components/ModelSettings";
import NodeDrawer from "./components/NodeDrawer";
import TelemetryBar from "./components/TelemetryBar";
import type { BenchmarkResults, GraphRAGResponse, LlmChoice, ProviderInfo, Subgraph, Telemetry } from "./types";

// React Flow and dagre are only needed once a graph exists, so they load as a separate chunk
// and the chat UI renders first.
const GraphView = lazy(() => import("./components/GraphView"));
const BenchmarkTab = lazy(() => import("./components/BenchmarkTab"));

const EMPTY: Subgraph = { nodes: [], edges: [] };
const SERVER_STAGES = new Set(["request", "embed", "vector", "graph", "server"]);
const STORAGE_KEY = "wissengraph.llm";
const FALLBACK_PROVIDERS: ProviderInfo[] = [
  { id: "openrouter", label: "OpenRouter", key_hint: "sk-or-…" },
  { id: "nvidia_nim", label: "NVIDIA", key_hint: "nvapi-…" },
  { id: "anthropic", label: "Anthropic (Claude)", key_hint: "sk-ant-…" },
  { id: "openai", label: "OpenAI", key_hint: "sk-…" },
];

/** The key lives in memory by default. Only an explicit "Remember for this tab" writes it to
 *  sessionStorage, which is cleared when the tab closes. */
function loadRemembered(): LlmChoice | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    const v = raw && JSON.parse(raw);
    return v && v.provider && v.apiKey && v.model ? (v as LlmChoice) : null;
  } catch { return null; }
}

export default function App() {
  const [view, setView] = useState<"ask" | "benchmark">("ask");
  // Benchmark results live here so switching tabs is instant and never refetches by itself.
  const [bench, setBench] = useState<{ data: BenchmarkResults | null; error: string | null; loading: boolean }>(
    { data: null, error: null, loading: false },
  );
  const benchAbort = useRef<AbortController | null>(null);
  const [serverProblem, setServerProblem] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const healthAbort = useRef<AbortController | null>(null);
  const [turn, setTurn] = useState<Turn | null>(null);
  const [subgraph, setSubgraph] = useState<Subgraph>(EMPTY);
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [final, setFinal] = useState<GraphRAGResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [maxHops, setMaxHops] = useState<2 | 3>(2);
  const [initialLlm] = useState(loadRemembered); // read sessionStorage once
  const [llm, setLlm] = useState<LlmChoice | null>(initialLlm);
  const [remembered, setRemembered] = useState(initialLlm !== null);
  const [providers, setProviders] = useState<ProviderInfo[]>(FALLBACK_PROVIDERS);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const llmRef = useRef(llm);
  llmRef.current = llm;
  const abortRef = useRef<AbortController | null>(null);
  const rafRef = useRef<number | null>(null);
  const answerRef = useRef("");

  const cancelFlush = () => {
    if (rafRef.current !== null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
  };
  useEffect(() => () => { abortRef.current?.abort(); cancelFlush(); }, []);
  useEffect(() => {
    const ctl = new AbortController();
    fetchProviders(ctl.signal).then((r) => { setProviders(r.providers); setDefaultModel(r.default_model); }).catch(() => undefined);
    return () => ctl.abort();
  }, []);

  const recheck = useCallback(() => {
    healthAbort.current?.abort();
    const ctl = new AbortController();
    healthAbort.current = ctl;
    setChecking(true);
    checkHealth(ctl.signal).then((problem) => {
      if (ctl.signal.aborted) return;
      setServerProblem(problem);
      setChecking(false);
    });
  }, []);
  useEffect(() => { recheck(); return () => healthAbort.current?.abort(); }, [recheck]);
  // When an answer fails because of the server side (not the model provider), the user most needs
  // to know whether a service is down. "llm" errors (a bad key, a provider rate limit) say nothing
  // about our services, so they do not trigger the check, which runs a live graph query.
  const failedStage = turn?.error?.stage;
  useEffect(() => {
    if (failedStage && SERVER_STAGES.has(failedStage)) recheck();
  }, [failedStage, recheck]);

  const loadBenchmark = useCallback(() => {
    benchAbort.current?.abort();
    const ctl = new AbortController();
    benchAbort.current = ctl;
    setBench((b) => ({ ...b, error: null, loading: true }));
    fetchBenchmark(ctl.signal)
      .then((data) => { if (!ctl.signal.aborted) setBench({ data, error: null, loading: false }); })
      .catch((e) => {
        if (ctl.signal.aborted) return;
        setBench((b) => ({ ...b, loading: false, error: e instanceof Error ? e.message : "Could not load the benchmark." }));
      });
  }, []);
  useEffect(() => {
    if (view === "benchmark" && !bench.data && !bench.loading && !bench.error) loadBenchmark();
  }, [view, bench, loadBenchmark]);
  useEffect(() => () => benchAbort.current?.abort(), []);

  const applyLlm = useCallback((choice: LlmChoice | null, remember: boolean) => {
    setLlm(choice); setRemembered(remember && choice !== null);
    try {
      if (choice && remember) sessionStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
      else sessionStorage.removeItem(STORAGE_KEY);
    } catch { /* storage unavailable: the key just stays in memory */ }
  }, []);
  const useDefault = useCallback(() => applyLlm(null, false), [applyLlm]);

  /** Push the accumulated text to state at most once per frame, however fast tokens arrive. */
  const flushAnswer = useCallback(() => {
    rafRef.current = null;
    const answer = answerRef.current;
    setTurn((t) => (t && t.answer !== answer ? { ...t, answer } : t));
  }, []);

  const ask = useCallback(async (question: string) => {
    abortRef.current?.abort(); // a new question cancels the previous request
    cancelFlush();
    const ctl = new AbortController();
    abortRef.current = ctl;
    answerRef.current = "";
    const chosen = llmRef.current;
    setTurn({ question, answer: "", phase: "searching", error: null, invalidCitations: [], ownKey: chosen !== null });
    setSubgraph(EMPTY); setTelemetry(null); setFinal(null); setSelectedId(null);
    try {
      for await (const ev of streamQuery(question, maxHops, ctl.signal, chosen)) {
        if (ctl.signal.aborted) return;
        if (ev.event === "retrieval") {
          setSubgraph(ev.data.subgraph); setTelemetry(ev.data.telemetry);
          setTurn((t) => (t && t.phase === "searching" ? { ...t, phase: "thinking" } : t));
        } else if (ev.event === "token") {
          answerRef.current += ev.data.text;
          if (rafRef.current === null) {
            rafRef.current = requestAnimationFrame(flushAnswer);
            // First token: switch the indicator right away instead of waiting for the next frame.
            setTurn((t) => (t && t.phase !== "streaming" ? { ...t, phase: "streaming" } : t));
          }
        } else if (ev.event === "final") {
          cancelFlush();
          setFinal(ev.data); setTelemetry(ev.data.telemetry);
          // Keep the graph that is already drawn so the layout does not jump.
          setSubgraph((s) => (s.nodes.length ? s : ev.data.subgraph));
          setTurn((t) => (t ? { ...t, answer: ev.data.answer || answerRef.current, phase: "done", invalidCitations: ev.data.invalid_citations } : t));
        } else if (ev.event === "error") {
          cancelFlush();
          setTurn((t) => (t ? { ...t, answer: answerRef.current, phase: "done", error: ev.data } : t));
        }
      }
      cancelFlush();
      setTurn((t) => (t && t.phase !== "done" ? { ...t, answer: answerRef.current, phase: "done" } : t));
    } catch (err) {
      if (ctl.signal.aborted) return;
      cancelFlush();
      const message = err instanceof TypeError ? "Could not reach the server. Is the backend running?" : "The connection was interrupted.";
      setTurn((t) => (t ? { ...t, answer: answerRef.current, phase: "done", error: { stage: "request", message } } : t));
    }
  }, [maxHops, flushAnswer]);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    cancelFlush();
    setTurn((t) => (t ? { ...t, answer: answerRef.current, phase: "done" } : t));
  }, []);

  const selected = useMemo(() => subgraph.nodes.find((n) => n.id === selectedId) ?? null, [subgraph, selectedId]);
  const select = useCallback((id: string | null) => {
    setSelectedId((cur) => (id === null ? null : subgraph.nodes.some((n) => n.id === id) ? id : cur));
  }, [subgraph]);
  const closeDrawer = useCallback(() => setSelectedId(null), []);
  const graphKey = useMemo(() => subgraph.nodes.map((n) => n.id).join("|"), [subgraph]);
  const selectedCitation = useMemo(
    () => (selected ? final?.citations.find((c) => c.node_id === selected.id) : undefined),
    [final, selected],
  );

  const busy = isBusy(turn);
  const noGraphNeeded = !!final && final.route !== "graph_rag";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">Wissen<span>Graph</span></div>
        <nav className="tabs" aria-label="Views">
          {(["ask", "benchmark"] as const).map((v) => (
            <button type="button" key={v} aria-current={view === v ? "page" : undefined} onClick={() => setView(v)}>
              {v === "ask" ? "Ask" : "Benchmark"}
            </button>
          ))}
        </nav>
        {view === "ask"
          ? <TelemetryBar telemetry={telemetry} model={final?.model ?? null} keySource={final?.key_source ?? null} />
          : <div className="telemetry" />}
        <ModelSettings providers={providers} defaultModel={defaultModel} choice={llm} remembered={remembered} onApply={applyLlm} />
      </header>
      {serverProblem && (
        <div className="status-banner" role="status">
          <span>{serverProblem}</span>
          <button type="button" onClick={recheck} disabled={checking}>{checking ? "Checking…" : "Check again"}</button>
        </div>
      )}
      {view === "benchmark" && (
        <ErrorBoundary label="The benchmark view failed to load">
          <Suspense fallback={<div className="bench" />}>
            <BenchmarkTab data={bench.data} error={bench.error} loading={bench.loading} onRefresh={loadBenchmark} />
          </Suspense>
        </ErrorBoundary>
      )}
      {/* Stays mounted while the benchmark is shown, so the graph keeps its pan and zoom. */}
      <div className="main" hidden={view !== "ask"}>
        <section className="pane-left">
          <div className="pane-scroll">
            <ChatBody turn={turn} nodes={subgraph.nodes} onAsk={ask} onCite={select} onUseDefault={useDefault} />
            {final && <Citations citations={final.citations} onSelect={select} />}
            {final && <InsightCards neighbors={final.neighbors} onSelect={select} />}
          </div>
          <div className="pane-footer">
            <ChatInput busy={busy} maxHops={maxHops} onMaxHops={setMaxHops} onAsk={ask} onStop={stop} />
          </div>
        </section>
        <section className="pane-right" aria-label="Knowledge graph">
          {subgraph.nodes.length ? (
            <>
              <ErrorBoundary label="The graph failed to load">
                <Suspense fallback={<div className="graph-empty"><span className="serif">Loading graph…</span></div>}>
                  <GraphView key={graphKey} subgraph={subgraph} selectedId={selectedId} onSelect={select} />
                </Suspense>
              </ErrorBoundary>
              {selected && (
                <NodeDrawer key={selected.id} node={selected} subgraph={subgraph} citation={selectedCitation}
                  onSelect={select} onClose={closeDrawer} />
              )}
            </>
          ) : (
            <div className="graph-empty">
              <div>
                <span className="serif">{busy ? "Walking the graph…" : "The reasoning path appears here."}</span>
                {noGraphNeeded ? "No graph was needed for this message." : "Only the concepts retrieved for your question are drawn."}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
