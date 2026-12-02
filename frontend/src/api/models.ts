import { apiUrl } from "./base";
import type { ModelOption, ProviderId, ProvidersResponse } from "../types";

export async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return body.detail[0].msg;
  } catch { /* fall through */ }
  return `The server returned an error (${res.status}).`;
}

export async function fetchProviders(signal?: AbortSignal): Promise<ProvidersResponse> {
  const res = await fetch(apiUrl("/api/providers"), { signal });
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}

/** Asks the server to check the key with the provider and return the approved models. */
export async function fetchModels(provider: ProviderId, apiKey: string, signal?: AbortSignal): Promise<ModelOption[]> {
  let res: Response;
  try {
    res = await fetch(apiUrl("/api/models"), {
      method: "POST", signal,
      headers: { "Content-Type": "application/json", "X-LLM-API-Key": apiKey },
      body: JSON.stringify({ provider }),
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new Error("Could not reach the server. Is the backend running?");
  }
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}
