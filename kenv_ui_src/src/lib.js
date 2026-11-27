// Data access and formatting. Read-only: every call is a GET to the local `kenv ui` server (see ui_api in kenv.py).
import { useEffect, useState } from "react";

export async function api(path, params = {}) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  const r = await fetch(`/api/${path}${q.toString() ? "?" + q : ""}`, { credentials: "same-origin" });
  let body = null;
  try { body = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error((body && body.error) || (r.status === 401 ? "Access token missing. Open the link that `kenv ui` printed." : `HTTP ${r.status}`));
  return body;
}

export function useApi(path, params, enabled = true, pollMs = 0) {
  const [state, set] = useState({ data: null, error: null, loading: enabled });
  const key = path + JSON.stringify(params);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!enabled) return undefined;
    let dead = false;
    set((s) => ({ ...s, loading: s.data === null || tick === 0 }));
    const run = () => api(path, params)
      .then((data) => !dead && set({ data, error: null, loading: false }))
      .catch((error) => !dead && set((s) => ({ data: s.data, error: error.message, loading: false })));
    run();
    const id = pollMs ? setInterval(run, pollMs) : null;
    return () => { dead = true; if (id) clearInterval(id); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, enabled, tick, pollMs]);
  return { ...state, reload: () => setTick((t) => t + 1) };
}

export const store = {   // per-viewer conveniences only; the dashboard works without them
  get: (k, d) => { try { return window.localStorage.getItem(k) || d; } catch (e) { return d; } },
  set: (k, v) => { try { window.localStorage.setItem(k, v); } catch (e) { /* private window */ } },
};

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* fall through */ }
  try {
    const t = document.createElement("textarea");
    t.value = text; t.style.position = "fixed"; t.style.opacity = "0";
    document.body.appendChild(t); t.select();
    const ok = document.execCommand("copy");
    t.remove();
    return ok;
  } catch (e) { return false; }
}

export const human = (n) => {
  if (n === null || n === undefined) return "-";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let x = Number(n);
  while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
  return `${i ? x.toFixed(1) : x.toFixed(0)} ${u[i]}`;
};
export const dur = (s) => {
  if (s === null || s === undefined) return "-";
  s = Math.round(s); const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
};
export const when = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "-");
export const ago = (iso) => {
  if (!iso) return "never";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)}m ago` : s < 86400 ? `${Math.floor(s / 3600)}h ago` : `${Math.floor(s / 86400)}d ago`;
};
export const num = (x) => (typeof x === "number" ? (Number.isInteger(x) ? x : Number(x.toPrecision(5))) : x);
export const isGpu = (g) => !!g && g !== "none";
export const plural = (n, one, many) => `${n} ${n === 1 ? one : many || one + "s"}`;

// How the Ollama models got stored (see OLLAMA_METHODS in kenv.py).
export const UPLOADS = {
  kernel: { label: "Kaggle Secrets", note: "the builder kernel uploaded it", tone: "good" },
  kagglehub: { label: "Session login", note: "the builder kernel uploaded it", tone: "good" },
  output: { label: "Builder output", note: "kept on Kaggle, no dataset yet", tone: "warn" },
  local: { label: "This machine", note: "the tar was downloaded here first", tone: "warn" },
};
