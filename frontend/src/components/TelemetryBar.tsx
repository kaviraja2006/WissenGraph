import { memo } from "react";
import type { Telemetry } from "../types";
import { ms } from "./format";

const FIELDS: [keyof Telemetry, string][] = [
  ["embed_ms", "embed"], ["vector_ms", "vector"], ["keyword_ms", "keyword"], ["graph_ms", "graph"],
  ["rank_ms", "rank"], ["first_token_ms", "first token"], ["total_ms", "total"],
];

function TelemetryBar({ telemetry, model, keySource }: {
  telemetry: Telemetry | null; model: string | null; keySource: string | null;
}) {
  const shown = telemetry ? FIELDS.filter(([k]) => telemetry[k] != null) : [];
  return (
    <div className="telemetry" aria-label="Timings">
      {shown.map(([k, label]) => (
        <span className="m" key={k}>{label} <b>{ms(telemetry![k])}</b></span>
      ))}
      {model && <span className="model-tag">{model}{keySource === "default" ? " · default key" : keySource === "user" ? " · your key" : ""}</span>}
    </div>
  );
}

export default memo(TelemetryBar);
