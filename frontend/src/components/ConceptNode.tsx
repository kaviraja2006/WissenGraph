import { memo, type CSSProperties } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { NodeRole, SubgraphNode } from "../types";
import { levelColor, levelName } from "./format";

export type ConceptData = { node: SubgraphNode; selected: boolean; dim: boolean };
export type ConceptFlowNode = Node<ConceptData, "concept">;

const ROLE_TEXT: Record<NodeRole, string> = {
  anchor: "entry point", primary: "key concept", match: "text match", neighbor: "related", context: "parent context",
};

function ConceptNode({ data }: NodeProps<ConceptFlowNode>) {
  const { node, selected, dim } = data;
  const cls = ["cnode", node.role === "anchor" ? "anchor" : "", selected ? "selected" : "", dim ? "dim" : ""].join(" ");
  return (
    <div className={cls} style={{ "--c": levelColor(node.level) } as CSSProperties}>
      <Handle type="target" position={Position.Left} />
      <div className="lv">L{node.level} · {levelName(node.level)}</div>
      <div className="t">{node.title}</div>
      <div className="r">{ROLE_TEXT[node.role]}</div>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

export default memo(ConceptNode);
