// Mirrors backend/app/models.py
export type Level = 1 | 2 | 3 | 4;
export type EdgeType = "PART_OF" | "DEPENDS_ON" | "CAUSES_TRADEOFF" | "MITIGATED_BY" | "ALTERNATIVE_TO";
export type NodeRole = "anchor" | "primary" | "match" | "neighbor" | "context";
export type Route = "graph_rag" | "small_talk" | "off_topic";

export interface SubgraphNode {
  id: string; title: string; level: Level; domain: string; summary: string; description: string;
  tags: string[]; aliases: string[]; role: NodeRole; score: number;
}
export interface Edge { source: string; target: string; type: EdgeType; note: string }
export interface Subgraph { nodes: SubgraphNode[]; edges: Edge[] }
export interface Citation { node_id: string; title: string; level: Level; score: number; cited_in_answer: boolean }
export interface NeighborInsight { node_id: string; title: string; relation: EdgeType; connected_to: string; summary: string }
export interface Telemetry {
  route_ms?: number | null; embed_ms?: number | null; vector_ms?: number | null; keyword_ms?: number | null;
  graph_ms?: number | null; rank_ms?: number | null; first_token_ms?: number | null;
  llm_ms?: number | null; total_ms?: number | null;
}
export interface GraphRAGResponse {
  route: Route; answer: string; model: string | null; key_source: "default" | "user" | null;
  citations: Citation[]; neighbors: NeighborInsight[]; subgraph: Subgraph; telemetry: Telemetry;
  invalid_citations: string[];
}

export type StreamEvent =
  | { event: "retrieval"; data: { subgraph: Subgraph; telemetry: Telemetry } }
  | { event: "token"; data: { text: string } }
  | { event: "final"; data: GraphRAGResponse }
  | { event: "error"; data: { stage: string; message: string } };

export const LEVEL_LABEL: Record<Level, string> = { 1: "Domain", 2: "Pattern", 3: "Component", 4: "Trade-off" };
export const EDGE_LABEL: Record<EdgeType, string> = {
  PART_OF: "part of", DEPENDS_ON: "depends on", CAUSES_TRADEOFF: "causes trade-off",
  MITIGATED_BY: "mitigated by", ALTERNATIVE_TO: "alternative to",
};

export type ProviderId = "openrouter" | "nvidia_nim" | "anthropic" | "openai";
export interface ProviderInfo { id: ProviderId; label: string; key_hint: string }
export interface ProvidersResponse { providers: ProviderInfo[]; default_model: string | null }
export interface ModelOption { id: string; label: string; recommended: boolean }
/** The user's own key and model. null in state means "use the server's default". */
export interface LlmChoice { provider: ProviderId; apiKey: string; model: string }

// --- benchmark (mirrors data/benchmark_results.json, written by backend/eval.py) ---
export interface BenchmarkEdge { source: string; type: EdgeType; target: string; found: boolean }
export interface BenchmarkQuestion {
  id: string; question: string; route: Route;
  expected_nodes: string[]; retrieved_nodes: string[]; missed_nodes: string[];
  precision: number; max_precision: number; recall: number;
  expected_edges: BenchmarkEdge[]; edges_found: number; multi_hop: boolean; chain_complete: boolean;
}
export interface RoutingRow { message: string; expected: string; got: string }
export interface BenchmarkResults {
  generated_at: string;
  config: { k: number; max_hops: number; with_llm: boolean };
  retrieval: {
    questions: number; precision_at_5: number | null; max_precision_at_5: number | null; recall_at_5: number | null;
    edge_recall: number | null; multi_hop_questions: number; multi_hop_accuracy: number | null;
  };
  latency_ms: Record<string, number | null>;
  routing: { total: number; correct: number; accuracy: number | null; wrongly_blocked: RoutingRow[]; failures: RoutingRow[] };
  llm: null | {
    model: string; answered: number; citations_total: number; invalid_citations: number;
    invalid_citation_rate: number | null; median_first_token_ms: number | null; median_llm_ms: number | null;
  };
  questions: BenchmarkQuestion[];
}
