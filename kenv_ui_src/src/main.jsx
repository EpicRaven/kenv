// kenv dashboard, laid out as an IDE workspace: activity bar, version explorer, a tabbed workspace panel with the
// session strip docked under it, a status bar, and a command palette (Ctrl/Cmd+K).
// Read-only: every call is a GET to the local `kenv ui` server (see ui_api in kenv.py).
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Icon } from "./icons.jsx";
import { ago, copyText, dur, isGpu, num, plural, store, useApi, when } from "./lib.js";
import { Branch, Empty, Fail, Meter, Metric, Pane, Spinner, State, Tag, Tags, Wait } from "./ui.jsx";
import { Deps, Diff, IO, Logs, Ollama, Overview, Quota, Resources, Runs, Sessions } from "./pages.jsx";

const AREAS = [
  { key: "overview", label: "Overview", icon: "overview" },
  { key: "version", label: "Version workspace", icon: "versions" },
  { key: "diff", label: "Compare versions", icon: "diff", multi: true },
  { key: "ollama", label: "Ollama models", icon: "ollama" },
  { key: "quota", label: "GPU quota", icon: "quota", multi: true },
];
const TABS = [
  { key: "sessions", label: "Sessions", icon: "sessions" },
  { key: "runs", label: "Runs and metrics", icon: "runs" },
  { key: "resources", label: "Resources", icon: "resources" },
  { key: "io", label: "Inputs and outputs", icon: "io" },
  { key: "deps", label: "Dependencies", icon: "deps" },
  { key: "logs", label: "Logs", icon: "logs" },
];
const PAGES = [...AREAS.filter((a) => a.key !== "version"), ...TABS];
const isTab = (p) => TABS.some((t) => t.key === p);
const THEMES = { dark: { next: "light", icon: "moon", label: "Dark" }, light: { next: "auto", icon: "sun", label: "Light" }, auto: { next: "dark", icon: "auto", label: "Match system" } };
const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test((e.target && e.target.tagName) || "") || (e.target && e.target.isContentEditable);

// ---------------------------------------------------------------- explorer: every version, grouped by branch
function Explorer({ ov, liveIn, rows, version, pick, onClose }) {
  const [q, setQ] = useState("");
  const groups = useMemo(() => {
    const order = [...new Set([...ov.branches.map((b) => b.name), ...rows.map((r) => r.branch)])];
    const hit = (r) => !q || `${r.version} ${r.name || ""} ${r.branch} ${r.message || ""} ${(r.tags || []).join(" ")}`.toLowerCase().includes(q.toLowerCase());
    return order.map((b) => ({ name: b, items: rows.filter((r) => r.branch === b && hit(r)).reverse() })).filter((g) => g.items.length);
  }, [ov, rows, q]);
  return (
    <aside className="explorer" aria-label="Versions">
      <div className="ex-head">
        <div className="proj" title={ov.project}>{ov.project}</div>
        <button type="button" className="iconbtn" title="Hide the explorer (Ctrl+B)" aria-label="Hide the explorer" onClick={onClose}><Icon name="sidebar" size={15} /></button>
      </div>
      <div className="ex-sub"><span>Versions</span><span className="count">{rows.length}</span></div>
      {rows.length > 6 ? (
        <label className="search ex-filter"><Icon name="search" size={14} /><input type="search" value={q} placeholder="Filter versions" aria-label="Filter versions" onChange={(e) => setQ(e.target.value)} /></label>) : null}
      <div className="ex-list">
        {groups.map((g) => (
          <div className="ex-group" key={g.name}>
            <div className="ex-branch"><Branch name={g.name} />{g.name === ov.branch ? <span className="dim">current</span> : null}</div>
            {g.items.map((r) => {
              const m = Object.entries(r.metrics || {})[0];
              return (
                <button type="button" key={r.version} className={`ex-item ${r.version === version ? "on" : ""}`} aria-current={r.version === version ? "true" : undefined} onClick={() => pick(r.version)}>
                  <i className={`vdot ${liveIn.includes(r.version) ? "live" : r.active ? "active" : ""}`} title={liveIn.includes(r.version) ? "A session is running in this version" : r.active ? "Active version" : undefined} />
                  <span className="l1"><b>{r.version}</b>{r.name ? <span className="nm">{r.name}</span> : null}<time title={when(r.last_used)}>{ago(r.last_used)}</time></span>
                  <span className="l2">{r.message || (r.committed ? "No commit message" : "Never committed")}</span>
                  {m || (r.tags || []).length ? <span className="l3">{(r.tags || []).map((t) => <em key={t}>{t}</em>)}{m ? <span className="mt">{m[0]} {num(m[1])}</span> : null}</span> : null}
                </button>);
            })}
          </div>))}
        {groups.length === 0 ? <div className="ex-none">{rows.length ? "No version matches the filter" : "No versions yet"}</div> : null}
      </div>
    </aside>
  );
}

// ---------------------------------------------------------------- session strip: every session of the project, in order
function Strip({ timeline, rows, version, pick }) {
  const box = useRef(null);
  const groups = useMemo(() => {
    const out = [];
    timeline.forEach((s) => {
      const g = out[out.length - 1];
      if (g && g.version === s.version) g.items.push(s); else out.push({ version: s.version, items: [s] });
    });
    return out;
  }, [timeline]);
  useEffect(() => { if (box.current) box.current.scrollLeft = box.current.scrollWidth; }, [timeline.length]);
  const idx = rows.findIndex((r) => r.version === version);
  const step = (d) => { const r = rows[idx + d]; if (r) pick(r.version); };
  const width = (s) => Math.round(Math.max(8, Math.min(72, 8 + Math.sqrt((s.duration_s || 0) / 60) * 7)));
  return (
    <div className="strip" aria-label="Sessions across the project">
      <div className="strip-ctl">
        <button type="button" className="iconbtn" disabled={idx <= 0} onClick={() => step(-1)} title="Previous version ( [ )" aria-label="Previous version"><Icon name="left" size={14} /></button>
        <span className="pos"><b>{version || "-"}</b><span className="dim">{idx >= 0 ? `${idx + 1} of ${rows.length}` : ""}</span></span>
        <button type="button" className="iconbtn" disabled={idx < 0 || idx >= rows.length - 1} onClick={() => step(1)} title="Next version ( ] )" aria-label="Next version"><Icon name="right" size={14} /></button>
      </div>
      <div className="strip-track" ref={box}>
        {groups.length === 0 ? <span className="dim strip-none">Sessions appear here once a kernel has run</span> : groups.map((g, gi) => (
          <div className={`sgroup ${g.version === version ? "on" : ""}`} key={`${g.version}-${gi}`}>
            <span className="sv">{g.version}</span>
            <div className="sblocks">
              {g.items.map((s) => (
                <button type="button" key={s.sid || s.start} className={`sblock ${isGpu(s.gpu) ? "gpu" : "cpu"} ${s.state === "running" ? "run" : ""}`} style={{ width: width(s) }}
                  onClick={() => pick(g.version, "sessions")}
                  title={`${g.version}, ${when(s.start)}\n${dur(s.duration_s)} on ${isGpu(s.gpu) ? "GPU " + s.gpu : "CPU"}${s.kind ? ", " + s.kind.replace("-", " ") : ""}\n${s.state === "running" ? "running now" : s.ended_by ? "ended: " + s.ended_by : s.state}`}
                  aria-label={`Session in ${g.version}, ${dur(s.duration_s)} on ${isGpu(s.gpu) ? "GPU" : "CPU"}, ${s.state === "running" ? "running now" : s.ended_by || s.state}`} />))}
            </div>
          </div>))}
      </div>
      <span className="legend"><i className="gpu" />GPU<i className="cpu" />CPU</span>
    </div>
  );
}

// ---------------------------------------------------------------- command palette
function Palette({ items, onClose }) {
  const [q, setQ] = useState("");
  const [at, setAt] = useState(0);
  const list = useRef(null);
  const shown = useMemo(() => {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    return items.filter((it) => words.every((w) => `${it.group} ${it.label} ${it.hint || ""}`.toLowerCase().includes(w))).slice(0, 60);
  }, [items, q]);
  useEffect(() => { setAt(0); }, [q]);
  useEffect(() => { const el = list.current && list.current.querySelector(".on"); if (el) el.scrollIntoView({ block: "nearest" }); }, [at]);
  const run = (it) => { if (it) { onClose(); it.run(); } };
  const onKey = (e) => {
    if (e.key === "Escape") { e.preventDefault(); onClose(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); setAt((a) => Math.min(shown.length - 1, a + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setAt((a) => Math.max(0, a - 1)); }
    else if (e.key === "Enter") { e.preventDefault(); run(shown[at]); }
  };
  let last = null;
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Command palette">
        <label className="pal-in"><Icon name="search" /><input autoFocus value={q} placeholder="Go to a page, open a version, copy a command" aria-label="Search commands" onChange={(e) => setQ(e.target.value)} onKeyDown={onKey} /><kbd>Esc</kbd></label>
        <div className="pal-list" ref={list} role="listbox">
          {shown.map((it, i) => {
            const head = it.group !== last ? <div className="pal-group" key={`g-${it.group}`}>{it.group}</div> : null;
            last = it.group;
            return (
              <React.Fragment key={`${it.group}-${it.label}`}>
                {head}
                <button type="button" role="option" aria-selected={i === at} className={`pal-item ${i === at ? "on" : ""}`} onMouseEnter={() => setAt(i)} onClick={() => run(it)}>
                  <Icon name={it.icon} size={15} /><span className="lb">{it.label}</span>{it.hint ? <span className="hint">{it.hint}</span> : null}
                </button>
              </React.Fragment>);
          })}
          {shown.length === 0 ? <div className="pal-none">Nothing matches "{q}"</div> : null}
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- the workspace
function VersionHead({ cur }) {
  return (
    <div className="vhead">
      <div className="vtitle">
        <h2>{cur.version}{cur.name ? <span>{cur.name}</span> : null}</h2>
        <Tags>
          {cur.active ? <State tone="good">active</State> : null}
          <Branch name={cur.branch} />
          {cur.accelerator ? <Tag>{cur.accelerator}</Tag> : null}
          {(cur.tags || []).map((t) => <Tag key={t} icon="tag">{t}</Tag>)}
          {cur.auto ? <Tag>auto-save</Tag> : null}
        </Tags>
      </div>
      <p className="vmsg">{cur.message || (cur.committed ? "No commit message" : "Not committed yet")}<span className="dim">{cur.committed ? `committed ${ago(cur.committed)}` : ""}</span><span className="dim">last used {ago(cur.last_used)}</span></p>
      {Object.keys(cur.metrics || {}).length ? <Tags>{Object.entries(cur.metrics).map(([k, v]) => <Metric key={k} name={k} value={num(v)} />)}</Tags> : null}
    </div>
  );
}

function Workspace({ mode, setMode }) {
  const ov = useApi("overview", {}, true, 15000);
  const rows = ov.data ? ov.data.versions : [];
  const hash = decodeURIComponent(window.location.hash.replace(/^#\/?/, "")).split("/");
  const [page, setPage] = useState(PAGES.some((p) => p.key === hash[0]) ? hash[0] : "overview");
  const [lastTab, setLastTab] = useState(isTab(hash[0]) ? hash[0] : "sessions");
  const [sel, setSel] = useState(hash[1] || null);
  const [explorer, setExplorer] = useState(() => store.get("kenv-ui-explorer", window.innerWidth > 900 ? "1" : "0") === "1");
  const [palette, setPalette] = useState(false);
  const [toast, setToast] = useState(null);
  const version = sel && rows.some((r) => r.version === sel) ? sel : ov.data ? (ov.data.only || ov.data.active || (rows.length ? rows[rows.length - 1].version : null)) : null;
  const area = isTab(page) ? "version" : page;
  useEffect(() => { window.history.replaceState(null, "", `#/${page}${version ? "/" + version : ""}`); }, [page, version]);
  useEffect(() => { if (isTab(page)) setLastTab(page); }, [page]);
  useEffect(() => { if (!toast) return undefined; const t = setTimeout(() => setToast(null), 1800); return () => clearTimeout(t); }, [toast]);

  const det = useApi("version", { v: version }, !!version && area === "version", 15000);
  const quotaQ = useApi("quota", {}, !!(ov.data && !ov.data.only), 60000);
  const olQ = useApi("ollama", {}, !!ov.data, 30000);

  const go = useCallback((p) => setPage(p === "version" ? lastTab : p), [lastTab]);
  const pick = useCallback((v, p) => {
    if (v) setSel(v);
    setPage((cur) => p || (isTab(cur) ? cur : lastTab));
    if (window.innerWidth <= 900) setExplorer(false);
  }, [lastTab]);
  const toggleExplorer = useCallback(() => setExplorer((x) => { store.set("kenv-ui-explorer", x ? "0" : "1"); return !x; }), []);
  const reload = useCallback(() => { ov.reload(); det.reload(); quotaQ.reload(); olQ.reload(); setToast("Reloaded"); }, [ov, det, quotaQ, olQ]);

  useEffect(() => {
    const onKey = (e) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((x) => !x); return; }
      if (mod && e.key.toLowerCase() === "b") { e.preventDefault(); toggleExplorer(); return; }
      if (typing(e) || mod || e.altKey || palette) return;
      if (e.key === "[" || e.key === "]") {
        const i = rows.findIndex((r) => r.version === version);
        const r = rows[i + (e.key === "]" ? 1 : -1)];
        if (r) { e.preventDefault(); setSel(r.version); }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [rows, version, palette, toggleExplorer]);

  const o = ov.data;
  const commands = useMemo(() => {
    if (!o) return [];
    const say = (text) => async () => setToast((await copyText(text)) ? "Copied to the clipboard" : "Could not copy");
    const first = olQ.data && olQ.data.dataset && (olQ.data.dataset.models || []).length ? olQ.data.dataset.models[0].name : "qwen2.5-coder:7b";
    return [
      ...PAGES.filter((p) => !(o.only && p.multi)).map((p) => ({ group: "Go to", label: p.label, icon: p.icon, hint: isTab(p.key) ? version || "" : "", run: () => setPage(p.key) })),
      ...[...rows].reverse().map((r) => ({ group: "Open version", label: `${r.version}${r.name ? " " + r.name : ""}`, icon: "versions", hint: r.message || r.branch, run: () => pick(r.version) })),
      { group: "View", label: explorer ? "Hide the explorer" : "Show the explorer", icon: "sidebar", hint: "Ctrl+B", run: toggleExplorer },
      { group: "View", label: "Reload the data", icon: "reload", run: reload },
      ...Object.entries(THEMES).map(([k, t]) => ({ group: "View", label: `Theme: ${t.label}`, icon: t.icon, hint: mode === k ? "current" : "", run: () => setMode(k) })),
      ...[["Start a session in this folder", "kenv init"], ["Run a script on Kaggle", "kenv run train.py"], ["Commit a version", 'kenv commit -m "message"'],
        ["Kernel usage", "kenv status"], ["Build Ollama models on Kaggle", `kenv ollama dataset build --model ${first}`], ["Serve a model on a Kaggle GPU", `kenv ollama serve --model ${first}`]]
        .map(([label, cmd]) => ({ group: "Copy a terminal command", label, icon: "copy", hint: cmd, run: say(cmd) })),
    ];
  }, [o, rows, version, explorer, mode, olQ.data, pick, reload, toggleExplorer, setMode]);

  if (ov.error && !o) return <div className="boot"><img src="/logo.svg" alt="" /><Fail error={ov.error} /></div>;
  if (!o) return <div className="boot"><img src="/logo.svg" alt="" /><Spinner label="Loading the project" /></div>;

  const quota = quotaQ.data;
  const running = (o.timeline || []).filter((s) => s.state === "running");   // kenv sessions and `kenv ollama serve` alike
  const live = o.live || running.length > 0;
  const cur = rows.find((r) => r.version === version);
  const meta = PAGES.find((p) => p.key === page) || PAGES[0];
  const nModels = olQ.data && olQ.data.dataset ? (olQ.data.dataset.models || []).length : 0;
  const panel = (fn) => <Wait q={det}>{(d) => (d.version === version ? <><Fail error={d.core_error} />{fn(d)}</> : <div className="center"><Spinner /></div>)}</Wait>;
  const body = {
    overview: () => <Overview ov={o} live={live} rows={rows} version={version} pick={pick} quota={quota} ollama={olQ.data} />,
    sessions: () => panel((d) => <Sessions d={d} />),
    runs: () => panel((d) => <Runs d={d} rows={rows} />),
    resources: () => panel((d) => <Resources d={d} rows={rows} />),
    io: () => panel((d) => <IO d={d} />),
    deps: () => panel((d) => <Deps d={d} />),
    logs: () => panel((d) => <Logs d={d} live={o.live} />),
    diff: () => <Diff rows={rows} />,
    quota: () => <Quota q={quota} />,
    ollama: () => <Ollama q={olQ} />,
  }[page];
  const theme = THEMES[mode] || THEMES.dark;
  const noVersions = rows.length === 0 && page !== "ollama" && page !== "quota";

  return (
    <div className={`app ${explorer ? "" : "no-explorer"}`}>
      <nav className="activity" aria-label="Areas">
        <img className="logo" src="/logo.svg" alt="kenv" />
        {AREAS.filter((a) => !(o.only && a.multi)).map((a) => (
          <button type="button" key={a.key} className={`act ${area === a.key ? "on" : ""}`} title={a.label} aria-label={a.label} aria-current={area === a.key ? "page" : undefined} onClick={() => go(a.key)}>
            <Icon name={a.icon} size={18} />
            {a.key === "ollama" && nModels ? <i className="badge">{nModels}</i> : null}
          </button>))}
        <span className="grow" />
        <button type="button" className="act" title="Command palette (Ctrl+K)" aria-label="Open the command palette" onClick={() => setPalette(true)}><Icon name="cmd" size={18} /></button>
        <button type="button" className="act" title="Reload the data" aria-label="Reload the data" onClick={reload}><Icon name="reload" size={18} /></button>
      </nav>

      {explorer ? <Explorer ov={o} liveIn={live ? (running.length ? running.map((s) => s.version) : [o.active]) : []} rows={rows} version={version} pick={pick} onClose={toggleExplorer} /> : null}
      {explorer ? <div className="ex-scrim" onClick={toggleExplorer} /> : null}

      <main className="work">
        <header className="work-head">
          {!explorer ? <button type="button" className="iconbtn" title="Show the explorer (Ctrl+B)" aria-label="Show the explorer" onClick={toggleExplorer}><Icon name="sidebar" size={15} /></button> : null}
          <div className="crumb">
            <span className="proj">{o.project}</span><Icon name="right" size={11} />
            <span className={area === "version" && cur ? "" : "here"}>{area === "version" ? "Versions" : meta.label}</span>
            {area === "version" && cur ? <><Icon name="right" size={11} /><span className="here">{cur.version}{cur.name ? ` ${cur.name}` : ""}</span></> : null}
          </div>
          {o.only ? <Tag>single version view</Tag> : null}
          <span className="grow" />
          {live ? <State tone="live">Session running</State> : null}
          <button type="button" className="palbtn" onClick={() => setPalette(true)}><Icon name="search" size={14} /><span>Search or jump to</span><kbd>Ctrl K</kbd></button>
        </header>

        {area === "version" && !noVersions ? (
          <div className="tabs" role="tablist" aria-label="Version pages">
            {TABS.map((t) => (
              <button type="button" key={t.key} role="tab" aria-selected={page === t.key} className={`tab ${page === t.key ? "on" : ""}`} onClick={() => setPage(t.key)}>
                <Icon name={t.icon} size={14} />{t.label}
              </button>))}
          </div>) : null}

        <div className={`work-body ${page === "logs" ? "tall" : ""}`} key={area === "version" ? "version" : page}>
          {ov.error ? <Fail error={`The dashboard server stopped answering (${ov.error}). Showing the last data it sent.`} /> : null}
          {noVersions ? <Pane><Empty>No versions yet. Run <code>kenv init</code> in this folder to create v1.</Empty></Pane> : (<>
            {area === "version" && cur ? <VersionHead cur={cur} /> : null}
            {body()}
          </>)}
        </div>

        {(area === "version" || area === "overview") && rows.length ? <Strip timeline={o.timeline || []} rows={rows} version={version} pick={pick} /> : null}
      </main>

      <footer className="status">
        <Branch name={o.branch} />
        <span>{o.active ? `Active ${o.active}` : "No active version"}</span>
        <span className="hide-s">{plural(rows.length, "version")}</span>
        <span className="grow" />
        {quota ? (
          <button type="button" className="sbtn quota" onClick={() => setPage("quota")} title="GPU hours this week, estimated from kenv's own session logs">
            <span>GPU {quota.used_h.toFixed(1)} of {quota.limit_h} h</span>
            <Meter pct={quota.pct} tone={quota.pct >= 100 ? "bad" : quota.pct >= Math.min(...quota.warn) ? "warn" : ""} label="GPU hours used this week" />
          </button>) : null}
        <span className="hide-s" title={when(o.generated)}>Read {ago(o.generated)}</span>
        <button type="button" className="sbtn" onClick={() => setMode(theme.next)} title={`Theme: ${theme.label}. Click to switch.`}><Icon name={theme.icon} size={13} />{theme.label}</button>
        <span>kenv {o.kenv}</span>
      </footer>

      {palette ? <Palette items={commands} onClose={() => setPalette(false)} /> : null}
      {toast ? <div className="toast" role="status">{toast}</div> : null}
    </div>
  );
}

function App() {
  const mq = useMemo(() => window.matchMedia("(prefers-color-scheme: dark)"), []);
  const [sys, setSys] = useState(mq.matches);
  const [mode, setModeRaw] = useState(() => { const m = store.get("kenv-ui-theme", "dark"); return THEMES[m] ? m : "dark"; });
  useEffect(() => { const f = (e) => setSys(e.matches); mq.addEventListener("change", f); return () => mq.removeEventListener("change", f); }, [mq]);
  const dark = mode === "dark" || (mode === "auto" && sys);
  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; }, [dark]);
  const setMode = useCallback((m) => { setModeRaw(m); store.set("kenv-ui-theme", m); }, []);
  return <Workspace mode={mode} setMode={setMode} />;
}

createRoot(document.getElementById("root")).render(<App />);
