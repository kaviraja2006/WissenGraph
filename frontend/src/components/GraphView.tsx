import { memo, useMemo } from "react";
import { Background, Controls, MarkerType, ReactFlow, type Edge as FlowEdge } from "@xyflow/react";
import dagre from "@dagrejs/dagre";
import ConceptNode, { type ConceptFlowNode } from "./ConceptNode";
import { EDGE_LABEL, LEVEL_LABEL, type EdgeType, type Level, type Subgraph } from "../types";
import { levelColor } from "./format";

const NODE_W = 180;
const NODE_H = 72;
const nodeTypes = { concept: ConceptNode };

const EDGE_COLOR: Record<EdgeType, string> = {
  PART_OF: "#5c5470", DEPENDS_ON: "#8f85a8", CAUSES_TRADEOFF: "#f2a27a",
  MITIGATED_BY: "#6fd1b4", ALTERNATIVE_TO: "#7db8f5",
};

function layout(sub: Subgraph): { x: number; y: number; id: string }[] {
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir: "LR", nodesep: 36, ranksep: 110, marginx: 20, marginy: 20 });
  g.setDefaultEdgeLabel(() => ({}));
  sub.nodes.forEach((n) => g.setNode(n.id, { width: NODE_W, height: NODE_H }));
  const ids = new Set(sub.nodes.map((n) => n.id));
  sub.edges.forEach((e) => { if (ids.has(e.source) && ids.has(e.target)) g.setEdge(e.source, e.target); });
  dagre.layout(g);
  return sub.nodes.map((n) => {
    const p = g.node(n.id);
    return { id: n.id, x: p.x - NODE_W / 2, y: p.y - NODE_H / 2 };
  });
}

function GraphView({ subgraph, selectedId, onSelect }: {
  subgraph: Subgraph; selectedId: string | null; onSelect: (id: string | null) => void;
}) {
  // Positions depend only on the graph itself, so selecting a node does not re-run the layout.
  const positions = useMemo(() => layout(subgraph), [subgraph]);

  const connected = useMemo(() => {
    if (!selectedId) return null;
    const s = new Set([selectedId]);
    subgraph.edges.forEach((e) => {
      if (e.source === selectedId) s.add(e.target);
      if (e.target === selectedId) s.add(e.source);
    });
    return s;
  }, [subgraph, selectedId]);

  const nodes: ConceptFlowNode[] = useMemo(() => {
    const byId = new Map(subgraph.nodes.map((n) => [n.id, n]));
    return positions.map((p) => ({
      id: p.id, type: "concept" as const, position: { x: p.x, y: p.y },
      data: { node: byId.get(p.id)!, selected: p.id === selectedId, dim: connected ? !connected.has(p.id) : false },
    }));
  }, [positions, subgraph, selectedId, connected]);

  const edges: FlowEdge[] = useMemo(() => {
    const ids = new Set(subgraph.nodes.map((n) => n.id));
    return subgraph.edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => {
      const color = EDGE_COLOR[e.type];
      const active = !selectedId || e.source === selectedId || e.target === selectedId;
      return {
        id: `${e.source}|${e.type}|${e.target}`, source: e.source, target: e.target, type: "default",
        label: EDGE_LABEL[e.type], animated: e.type === "CAUSES_TRADEOFF" || e.type === "MITIGATED_BY",
        markerEnd: { type: MarkerType.ArrowClosed, color, width: 18, height: 18 },
        style: { stroke: color, strokeWidth: active ? 1.8 : 1, opacity: active ? 1 : 0.25 },
        labelStyle: { fill: "#b4adc2", fontSize: 11, fontWeight: 500 },
        labelBgPadding: [6, 3] as [number, number], labelBgBorderRadius: 6,
        labelBgStyle: { fill: "#0a080d", fillOpacity: 0.9 },
      };
    });
  }, [subgraph, selectedId]);

  return (
    <>
      <div className="legend" aria-label="Legend">
        {([1, 2, 3, 4] as Level[]).map((l) => (
          <span key={l}><i className="dot" style={{ ["--c" as string]: levelColor(l) }} />{LEVEL_LABEL[l]}</span>
        ))}
      </div>
      <ReactFlow
        nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.2 }}
        minZoom={0.2} maxZoom={1.6} nodesDraggable nodesConnectable={false} elementsSelectable={false}
        onNodeClick={(_, n) => onSelect(n.id)} onPaneClick={() => onSelect(null)}
        proOptions={{ hideAttribution: false }}
      >
        <Background color="#2a2434" gap={26} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </>
  );
}

export default memo(GraphView);
