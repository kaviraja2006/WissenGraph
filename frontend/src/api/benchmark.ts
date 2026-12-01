import type { BenchmarkResults } from "../types";
import { errorMessage } from "./models";

export async function fetchBenchmark(signal?: AbortSignal): Promise<BenchmarkResults> {
  const res = await fetch("/api/benchmark", { signal });
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}
