import { memo, useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { fetchModels } from "../api/models";
import type { LlmChoice, ModelOption, ProviderId, ProviderInfo } from "../types";

interface Props {
  providers: ProviderInfo[];
  defaultModel: string | null;
  choice: LlmChoice | null;
  remembered: boolean;
  onApply: (choice: LlmChoice | null, remember: boolean) => void;
}

function ModelSettings({ providers, defaultModel, choice, remembered, onApply }: Props) {
  const [open, setOpen] = useState(false);
  const [provider, setProvider] = useState<ProviderId>(choice?.provider ?? providers[0]?.id ?? "openrouter");
  const [key, setKey] = useState(choice?.apiKey ?? "");
  const [models, setModels] = useState<ModelOption[]>([]);
  const [model, setModel] = useState(choice?.model ?? "");
  const [remember, setRemember] = useState(remembered);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const firstFieldRef = useRef<HTMLSelectElement>(null);
  // Verified lists for this tab, so switching providers and back with the same key does not
  // hit the server again. Memory only, like the key itself.
  const cacheRef = useRef(new Map<string, ModelOption[]>());

  useEffect(() => () => abortRef.current?.abort(), []);

  const close = useCallback((returnFocus: boolean) => {
    setOpen(false);
    if (returnFocus) buttonRef.current?.focus();
  }, []);

  useEffect(() => {
    if (!open) return;
    firstFieldRef.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close(true); };
    const onDown = (e: MouseEvent) => { if (!rootRef.current?.contains(e.target as Node)) close(false); };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onDown);
    return () => { window.removeEventListener("keydown", onKey); window.removeEventListener("mousedown", onDown); };
  }, [open, close]);

  // Changing the provider or the key invalidates the list: it was checked against the old ones.
  const resetList = () => { abortRef.current?.abort(); setModels([]); setModel(""); setError(null); setLoading(false); };

  // The choice was cleared from outside (for example "Switch to the default model" in the
  // answer): forget the old key and list so reopening the panel does not show stale state.
  useEffect(() => {
    if (choice !== null) return;
    abortRef.current?.abort();
    cacheRef.current.clear();
    setKey(""); setModels([]); setModel(""); setRemember(false); setError(null); setLoading(false);
  }, [choice]);

  const showModels = (list: ModelOption[]) => {
    setModels(list);
    setModel((list.find((m) => m.recommended) ?? list[0])?.id ?? "");
  };

  const load = async (e?: FormEvent) => {
    e?.preventDefault();
    const trimmed = key.trim();
    if (!trimmed || loading) return;
    const cacheKey = `${provider}\u0000${trimmed}`;
    const cached = cacheRef.current.get(cacheKey);
    if (cached) { setError(null); showModels(cached); return; }

    abortRef.current?.abort();
    const ctl = new AbortController();
    abortRef.current = ctl;
    setLoading(true); setError(null); setModels([]); setModel("");
    try {
      const list = await fetchModels(provider, trimmed, ctl.signal);
      if (ctl.signal.aborted) return;
      cacheRef.current.set(cacheKey, list);
      showModels(list);
    } catch (err) {
      if (ctl.signal.aborted) return;
      setError(err instanceof Error ? err.message : "Could not check the key.");
    } finally {
      if (!ctl.signal.aborted) setLoading(false);
    }
  };

  const providerLabel = (id: ProviderId) => providers.find((p) => p.id === id)?.label ?? id;
  const hint = providers.find((p) => p.id === provider)?.key_hint;
  const current = choice ? `${providerLabel(choice.provider)} · ${choice.model.split("/").pop()}` : `Default · ${defaultModel?.split("/").pop() ?? "server model"}`;

  const apply = () => {
    if (!model) return;
    onApply({ provider, apiKey: key.trim(), model }, remember);
    close(true);
  };
  const useDefault = () => {
    onApply(null, false); // the effect above clears the form
    close(true);
  };

  return (
    <div className="settings" ref={rootRef}>
      <button type="button" ref={buttonRef} className="settings-btn" onClick={() => (open ? close(true) : setOpen(true))}
        aria-expanded={open} aria-haspopup="dialog">
        <span className={`key-dot${choice ? " own" : ""}`} aria-hidden />
        <span className="settings-label">{current}</span>
        <span aria-hidden>▾</span>
      </button>

      {open && (
        <div className="settings-panel" role="dialog" aria-label="Model settings">
          <div className="eyebrow">Answer model</div>
          <p className="note" style={{ margin: "6px 0 14px" }}>
            Works out of the box with the app&rsquo;s default model, within usage limits. Add your own key to choose a model and skip those limits.
          </p>

          <form onSubmit={load} className="settings-form">
            <label>
              <span className="eyebrow">Provider</span>
              <select ref={firstFieldRef} value={provider} onChange={(e) => { setProvider(e.target.value as ProviderId); resetList(); }}>
                {providers.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
              </select>
            </label>
            <label>
              <span className="eyebrow">API key</span>
              <input type="password" value={key} autoComplete="off" spellCheck={false} placeholder={hint}
                onChange={(e) => { setKey(e.target.value); resetList(); }} />
            </label>
            <button type="submit" className="btn ghost" disabled={!key.trim() || loading}>
              {loading ? "Checking key…" : "Load models"}
            </button>
          </form>

          {error && <div className="error-box" role="alert" style={{ marginTop: 12 }}>{error}</div>}

          {models.length > 0 && (
            <div className="settings-form" style={{ marginTop: 14 }}>
              <label>
                <span className="eyebrow">Model</span>
                <select value={model} onChange={(e) => setModel(e.target.value)}>
                  {models.map((m) => <option key={m.id} value={m.id}>{m.label}{m.recommended ? " (recommended)" : ""}</option>)}
                </select>
              </label>
              <label className="check">
                <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
                Remember for this tab
              </label>
              <button type="button" className="btn" onClick={apply} disabled={!model}>Use this model ↗</button>
            </div>
          )}

          <p className="note" style={{ marginTop: 14 }}>
            Your key is sent to this app&rsquo;s server only to call your provider. It is never stored or logged there, and it stays in this tab&rsquo;s memory
            {remember ? " (and this tab's session storage while “Remember” is on)" : " and is gone when you reload"}.
          </p>
          {choice && <button type="button" className="btn ghost" onClick={useDefault} style={{ marginTop: 6 }}>Use default</button>}
        </div>
      )}
    </div>
  );
}

export default memo(ModelSettings);
