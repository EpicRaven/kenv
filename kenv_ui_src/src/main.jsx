// kenv dashboard ("console" layout): dark navigation sidebar, a version rail that stays on screen, and the pages.
// Read-only: every call is a GET to the local `kenv ui` server (see ui_api in kenv.py).
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Alert, Button, Collapse, ConfigProvider, Drawer, Empty, Input, Progress, Segmented, Select, Spin, Switch, Table, Tag,
  Tooltip, Typography, theme,
} from "antd";
import {
  ApartmentOutlined, AppstoreOutlined, BranchesOutlined, CloudServerOutlined, CodeOutlined, DashboardOutlined,
  DiffOutlined, FieldTimeOutlined, FileSearchOutlined, LineChartOutlined, MenuOutlined, ReloadOutlined, RobotOutlined,
  ThunderboltOutlined,
} from "@ant-design/icons";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip as RTip, XAxis, YAxis,
} from "recharts";

const { Text } = Typography;

// ---------------------------------------------------------------- data
async function api(path, params = {}) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  const r = await fetch(`/api/${path}${q.toString() ? "?" + q : ""}`, { credentials: "same-origin" });
  let body = null;
  try { body = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error((body && body.error) || (r.status === 401 ? "Access token missing: open the link that `kenv ui` printed." : `HTTP ${r.status}`));
  return body;
}

function useApi(path, params, enabled = true, pollMs = 0) {
  const [state, set] = useState({ data: null, error: null, loading: enabled });
  const key = path + JSON.stringify(params);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!enabled) return undefined;
    let dead = false;
    set((s) => ({ ...s, loading: s.data === null || tick === 0 }));
    const run = () => api(path, params)
      .then((data) => !dead && set({ data, error: null, loading: false }))
      .catch((error) => !dead && set({ data: null, error: error.message, loading: false }));
    run();
    const id = pollMs ? setInterval(run, pollMs) : null;
    return () => { dead = true; if (id) clearInterval(id); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, enabled, tick, pollMs]);
  return { ...state, reload: () => setTick((t) => t + 1) };
}

const store = {   // per-viewer conveniences only; the page works without them
  get: (k, d) => { try { return window.localStorage.getItem(k) || d; } catch (e) { return d; } },
  set: (k, v) => { try { window.localStorage.setItem(k, v); } catch (e) { /* private window */ } },
};

// ---------------------------------------------------------------- formatting
const human = (n) => {
  if (n === null || n === undefined) return "-";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let x = Number(n);
  while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
  return `${i ? x.toFixed(1) : x.toFixed(0)} ${u[i]}`;
};
const dur = (s) => {
  if (s === null || s === undefined) return "-";
  s = Math.round(s); const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
};
const when = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "-");
const ago = (iso) => {
  if (!iso) return "never";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)}m ago` : s < 86400 ? `${Math.floor(s / 3600)}h ago` : `${Math.floor(s / 86400)}d ago`;
};
const num = (x) => (typeof x === "number" ? (Number.isInteger(x) ? x : Number(x.toPrecision(5))) : x);
const vlabel = (r) => (r.name ? `${r.version} · ${r.name}` : r.version);
const isGpu = (g) => g && g !== "none";

// ---------------------------------------------------------------- small building blocks
function Hash({ h }) {
  if (!h) return <Text type="secondary">-</Text>;
  return <Tooltip title={h}><Text className="mono" copyable={{ text: h }}>{h.slice(0, 12)}…</Text></Tooltip>;
}
function Fail({ error }) { return error ? <Alert type="error" showIcon message={error} /> : null; }
function Wait({ q, children }) {
  if (q.error) return <Fail error={q.error} />;
  if (q.loading && !q.data) return <div className="k-center"><Spin /></div>;
  return q.data ? children(q.data) : null;
}
function None({ children }) { return <div className="k-none">{children}</div>; }

function Panel({ title, extra, children, flush, className = "" }) {
  return (
    <section className={`k-panel ${flush ? "flush" : ""} ${className}`}>
      {title || extra ? <header><h3>{title}</h3>{extra ? <div className="k-panel-extra">{extra}</div> : null}</header> : null}
      <div className="k-panel-body">{children}</div>
    </section>
  );
}

function Stat({ label, value, sub, tone, children }) {
  return (
    <div className={`k-stat ${tone || ""}`}>
      <div className="lbl">{label}</div>
      <div className="val">{value}</div>
      {sub ? <div className="sub">{sub}</div> : null}
      {children}
    </div>
  );
}

function Cmd({ children }) {
  return <div className="k-cmd"><Text className="mono" copyable={{ text: children }}>{children}</Text></div>;
}

function Chart({ title, unit, kind = "bar", data, x, keys, height = 190 }) {
  const { token } = theme.useToken();
  const colors = [token.colorPrimary, "#f59e0b", "#10b981", "#ec4899"];
  const C = kind === "line" ? LineChart : BarChart;
  return (
    <Panel title={<>{title}{unit ? <span className="k-unit"> {unit}</span> : null}</>}>
      {data.length === 0 ? <None>no data</None> : (
        <ResponsiveContainer width="100%" height={height}>
          <C data={data} margin={{ top: 6, right: 8, bottom: 0, left: -14 }}>
            <CartesianGrid vertical={false} stroke={token.colorBorderSecondary} />
            <XAxis dataKey={x} tick={{ fontSize: 11, fill: token.colorTextSecondary }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fontSize: 11, fill: token.colorTextSecondary }} width={52} axisLine={false} tickLine={false} />
            <RTip cursor={{ fill: token.colorFillTertiary }} contentStyle={{ background: token.colorBgElevated, border: `1px solid ${token.colorBorder}`, borderRadius: 8, fontSize: 12 }} />
            {keys.length > 1 ? <Legend wrapperStyle={{ fontSize: 11 }} /> : null}
            {keys.map((k, i) => (kind === "line"
              ? <Line key={k} type="monotone" dataKey={k} stroke={colors[i % 4]} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} connectNulls />
              : <Bar key={k} dataKey={k} fill={colors[i % 4]} radius={[4, 4, 0, 0]} maxBarSize={56} isAnimationActive={false} />))}
          </C>
        </ResponsiveContainer>)}
    </Panel>
  );
}

// ---------------------------------------------------------------- overview
function Lineage({ ov, version, pick }) {
  return (
    <div className="k-lineage">
      {ov.branches.map((b) => (
        <div className="lane" key={b.name}>
          <div className="lname">
            <BranchesOutlined /> {b.name}
            <small>{b.name === ov.branch ? "current" : b.parent ? `from ${b.parent}` : ""}</small>
          </div>
          <div className="nodes">
            {b.versions.length ? b.versions.map((v, i) => (
              <React.Fragment key={v}>
                {i ? <span className="link" /> : null}
                <button type="button" className={`dot ${v === version ? "sel" : ""} ${v === ov.active ? "active" : ""}`} onClick={() => pick(v, "sessions")}>{v}</button>
              </React.Fragment>)) : <Text type="secondary">no commits yet</Text>}
          </div>
        </div>))}
    </div>
  );
}

function Overview({ ov, rows, version, pick, quota, ollama }) {
  const sessions = rows.reduce((a, r) => a + (r.sessions || 0), 0);
  const total = rows.reduce((a, r) => a + (r.total_s || 0), 0);
  const act = rows.find((r) => r.version === ov.active);
  const cols = [
    { title: "Version", dataIndex: "version", render: (_, r) => <a onClick={() => pick(r.version, "sessions")}><b>{r.version}</b>{r.name ? <Text type="secondary"> {r.name}</Text> : null}</a> },
    { title: "Tags", dataIndex: "tags", render: (t, r) => <>{r.active ? <Tag color="green">active</Tag> : null}{t.map((x) => <Tag key={x} color="purple">{x}</Tag>)}{r.auto ? <Tag>auto-save</Tag> : null}</> },
    { title: "Branch", dataIndex: "branch", render: (b) => <span className="k-branch"><BranchesOutlined /> {b}</span> },
    { title: "Message", dataIndex: "message", ellipsis: true, render: (m, r) => m || (r.committed ? "" : <Text type="secondary">never committed</Text>) },
    { title: "Sessions", dataIndex: "sessions", align: "right" },
    { title: "Time", dataIndex: "total_s", align: "right", render: (s) => <span className="num">{dur(s)}</span> },
    { title: "Last used", dataIndex: "last_used", render: (t) => <Tooltip title={when(t)}>{ago(t)}</Tooltip> },
    { title: "Metrics", dataIndex: "metrics", render: (m) => Object.entries(m || {}).map(([k, v]) => <Tag key={k} className="k-metric">{k} <b>{num(v)}</b></Tag>) },
  ];
  return (
    <div className="k-stack">
      <div className="k-stats">
        <Stat label="Versions" value={rows.length} sub={`${ov.branches.length} branch(es) · ${ov.tags.length} tag(s)`} />
        <Stat label="Sessions" value={sessions} sub={ov.live ? "one running now" : "none running"} tone={ov.live ? "good" : ""} />
        <Stat label="Kernel time" value={dur(total)} sub="across all versions" />
        {quota ? (
          <Stat label="GPU this week" value={`${quota.used_h.toFixed(1)} h`} sub={`of ${quota.limit_h} h · estimate`} tone={quota.pct >= 100 ? "bad" : quota.pct >= Math.min(...quota.warn) ? "warn" : ""}>
            <Progress percent={Math.min(100, Math.round(quota.pct))} showInfo={false} size="small" strokeColor={quota.pct >= 100 ? "#ef4444" : quota.pct >= Math.min(...quota.warn) ? "#f59e0b" : undefined} />
          </Stat>) : <Stat label="GPU this week" value="-" sub="not part of a single-version view" />}
      </div>
      <div className="k-grid-2">
        <Panel title="Active version" extra={act ? <a onClick={() => pick(act.version, "sessions")}>open →</a> : null}>
          {act ? (
            <div className="k-active">
              <div className="big">{act.version}{act.name ? <span> {act.name}</span> : null}</div>
              <div className="k-tags"><span className="k-branch"><BranchesOutlined /> {act.branch}</span>{act.accelerator ? <Tag color="purple">{act.accelerator}</Tag> : null}{act.tags.map((t) => <Tag key={t}>{t}</Tag>)}</div>
              <Text type="secondary">{act.message || "no commit message"} · last used {ago(act.last_used)}</Text>
              <div className="k-tags">{Object.entries(act.metrics || {}).map(([k, v]) => <Tag key={k} className="k-metric">{k} <b>{num(v)}</b></Tag>)}</div>
            </div>) : <None>no active version</None>}
        </Panel>
        <Panel title="Ollama models" extra={<a onClick={() => pick(null, "ollama")}>open →</a>}>
          {ollama && ollama.dataset ? (
            <div className="k-active">
              <Text className="mono">{ollama.dataset.ref}</Text>
              <div className="k-tags">{(ollama.dataset.models || []).map((m) => <Tag key={m.name} icon={<RobotOutlined />}>{m.name}</Tag>)}</div>
              <Text type="secondary">{(ollama.dataset.models || []).length} model(s) · {human(ollama.dataset.tar_bytes)} · updated {ago(ollama.dataset.updated)}</Text>
            </div>) : <None>No models dataset yet. Build one with <span className="mono">kenv ollama dataset build --model qwen2.5-coder:7b</span></None>}
        </Panel>
      </div>
      <Panel title="Lineage"><Lineage ov={ov} version={version} pick={pick} /></Panel>
      <Panel title="All versions" flush>
        <Table size="small" rowKey="version" columns={cols} dataSource={[...rows].reverse()} pagination={false} scroll={{ x: true }}
          rowClassName={(r) => (r.version === version ? "k-row-sel" : "")} />
      </Panel>
    </div>
  );
}

// ---------------------------------------------------------------- version pages
function SessionBars({ sessions }) {
  const max = Math.max(1, ...sessions.map((s) => s.duration_s || 0));
  const tone = { running: "run", ended: "", lost: "lost" };
  return (
    <div className="k-bars">
      {[...sessions].reverse().map((s) => (
        <div className="row" key={s.sid || s.start}>
          <div className="when">
            <div>{when(s.start)}</div>
            <small>{s.state === "running" ? "running now" : s.ended_by || s.state}{s.estimated ? " · end estimated" : ""}</small>
          </div>
          <div className="track">
            <div className={`fill ${isGpu(s.gpu) ? "gpu" : "cpu"} ${tone[s.state]}`} style={{ width: `${Math.max(2, (100 * (s.duration_s || 0)) / max)}%` }} />
          </div>
          <div className="meta">
            <span className="num">{dur(s.duration_s)}</span>
            {s.kind === "ollama-build" ? <Tag icon={<RobotOutlined />}>ollama build</Tag> : null}
            {s.kind === "ollama-serve" ? <Tag icon={<RobotOutlined />} color="purple">ollama serve</Tag> : null}
            <Tag color={isGpu(s.gpu) ? "purple" : undefined}>{isGpu(s.gpu) ? `GPU ${s.gpu}` : "CPU"}</Tag>
            {(s.gpu_log || []).length ? <Tooltip title="accelerator switches"><Tag>{s.gpu_log.length}×</Tag></Tooltip> : null}
          </div>
        </div>))}
    </div>
  );
}

function Sessions({ d }) {
  const total = d.sessions.reduce((a, s) => a + (s.duration_s || 0), 0);
  const gpu = d.sessions.filter((s) => isGpu(s.gpu)).reduce((a, s) => a + (s.duration_s || 0), 0);
  return (
    <div className="k-stack">
      <div className="k-stats">
        <Stat label="Sessions" value={d.sessions.length} sub={d.sessions.some((s) => s.state === "running") ? "one running now" : "all ended"} />
        <Stat label="Total time" value={dur(total)} />
        <Stat label="On a GPU" value={dur(gpu)} sub={total ? `${Math.round((100 * gpu) / total)}% of the time` : ""} />
        <Stat label="Longest" value={dur(Math.max(0, ...d.sessions.map((s) => s.duration_s || 0)))} />
      </div>
      <Panel title="Sessions, newest first" extra={<span className="k-legend"><i className="gpu" /> GPU <i className="cpu" /> CPU</span>}>
        {d.sessions.length === 0 ? <None>no sessions in this version yet</None> : <SessionBars sessions={d.sessions} />}
      </Panel>
    </div>
  );
}

function Runs({ d, rows }) {
  const metricNames = useMemo(() => [...new Set(Object.keys(d.metrics || {}))], [d]);
  const across = useMemo(() => {
    const names = [...new Set(rows.flatMap((r) => Object.entries(r.metrics || {}).filter(([, v]) => typeof v === "number").map(([k]) => k)))];
    return names.map((n) => ({ n, data: rows.filter((r) => typeof (r.metrics || {})[n] === "number").map((r) => ({ version: r.version, [n]: r.metrics[n] })) }));
  }, [rows]);
  const within = useMemo(() => {
    const by = {};
    [...d.runs].filter((r) => r.kind === "metric" && typeof r.value === "number").reverse().forEach((r) => { (by[r.name] = by[r.name] || []).push({ n: by[r.name].length + 1, value: r.value }); });
    return Object.entries(by);
  }, [d]);
  const cols = [
    { title: "Run", dataIndex: "id", width: 80, render: (x) => <span className="mono">{x}</span> },
    { title: "Kind", dataIndex: "kind", render: (k) => <Tag color={k === "ollama-build" ? "purple" : undefined}>{k}</Tag> },
    { title: "Label", dataIndex: "label", render: (l, r) => (r.kind === "metric" ? `${r.name} = ${num(r.value)}` : l) },
    { title: "Status", dataIndex: "status", render: (s, r) => <Tooltip title={r.error}><Tag color={s === "failed" ? "red" : "green"}>{s}</Tag></Tooltip> },
    { title: "Started", dataIndex: "started", render: when },
    { title: "Duration", dataIndex: "duration_s", align: "right", render: (s) => (s === undefined ? "" : <span className="num">{dur(s)}</span>) },
    { title: "RAM peak", dataIndex: "ram_peak_gb", align: "right", render: (x) => (x === undefined ? "" : <span className="num">{x} GB</span>) },
    { title: "VRAM peak", dataIndex: "vram_peak_gb", align: "right", render: (x) => (x === undefined ? "" : <span className="num">{x} GB</span>) },
  ];
  return (
    <div className="k-stack">
      <Panel title="Metrics of this version">{metricNames.length ? <div className="k-tags">{metricNames.map((k) => <Tag key={k} className="k-metric">{k} <b>{num(d.metrics[k])}</b></Tag>)}</div> : <None>none recorded (kenv.metric("auc", 0.93))</None>}</Panel>
      {across.length ? <div className="k-grid">{across.map((c) => <Chart key={c.n} kind="line" title={`${c.n} across versions`} data={c.data} x="version" keys={[c.n]} />)}</div> : null}
      {within.length ? <div className="k-grid">{within.map(([n, data]) => <Chart key={n} kind="line" title={`${n} within ${d.version}`} unit="by run" data={data} x="n" keys={["value"]} />)}</div> : null}
      <Panel title="Run history" flush>
        <Table size="small" rowKey="id" columns={cols} dataSource={d.runs} pagination={{ pageSize: 15, hideOnSinglePage: true }} scroll={{ x: true }} locale={{ emptyText: "no runs recorded yet" }} />
      </Panel>
    </div>
  );
}

function Resources({ d, rows }) {
  const per = (key) => rows.filter((r) => r.resources && r.resources[key] !== undefined).map((r) => ({ version: r.version, [key]: r.resources[key] }));
  const timed = d.runs.filter((r) => r.kind === "timed").reverse().map((r) => ({ run: r.id, label: r.label, ...r }));
  const res = d.resources || {};
  return (
    <div className="k-stack">
      <div className="k-stats five">
        <Stat label="RAM peak" value={`${res.ram_peak_gb ?? "-"} GB`} />
        <Stat label="VRAM peak" value={`${res.vram_peak_gb ?? "-"} GB`} />
        <Stat label="CPU peak" value={`${res.cpu_peak_pct ?? "-"} %`} />
        <Stat label="Disk peak" value={`${res.disk_peak_gb ?? "-"} GB`} />
        <Stat label="Runtime" value={`${res.runtime_min ?? "-"} min`} sub="last session" />
      </div>
      {rows.length > 1 ? (<>
        <h4 className="k-sub">Across versions</h4>
        <div className="k-grid">
          <Chart title="RAM peak" unit="GB" data={per("ram_peak_gb")} x="version" keys={["ram_peak_gb"]} />
          <Chart title="VRAM peak" unit="GB" data={per("vram_peak_gb")} x="version" keys={["vram_peak_gb"]} />
          <Chart title="CPU peak" unit="%" data={per("cpu_peak_pct")} x="version" keys={["cpu_peak_pct"]} />
          <Chart title="Disk peak" unit="GB" data={per("disk_peak_gb")} x="version" keys={["disk_peak_gb"]} />
          <Chart title="Runtime" unit="min" data={per("runtime_min")} x="version" keys={["runtime_min"]} />
        </div></>) : null}
      <h4 className="k-sub">Timed runs in {d.version} <Text type="secondary">kenv.time_start / time_end</Text></h4>
      {timed.length === 0 ? <Panel><None>no timed runs in this version</None></Panel> : (
        <div className="k-grid">
          <Chart title="RAM peak" unit="GB" data={timed} x="run" keys={["ram_peak_gb"]} />
          <Chart title="VRAM peak" unit="GB" data={timed} x="run" keys={["vram_peak_gb"]} />
          <Chart title="CPU average" unit="%" data={timed} x="run" keys={["cpu_avg_pct"]} />
          <Chart title="Disk change" unit="MB" data={timed} x="run" keys={["disk_delta_mb"]} />
          <Chart title="Duration" unit="s" data={timed} x="run" keys={["duration_s"]} />
        </div>)}
    </div>
  );
}

function IO({ d }) {
  const out = [
    { title: "Output file", dataIndex: "path", render: (p) => <Text className="mono">{p}</Text> },
    { title: "Size", dataIndex: "size", align: "right", render: (s) => <span className="num">{human(s)}</span>, sorter: (a, b) => (a.size || 0) - (b.size || 0) },
    { title: "SHA-256", dataIndex: "sha256", render: (h) => <Hash h={h} /> },
  ];
  const total = d.io.outputs.reduce((a, o) => a + (o.size || 0), 0);
  return (
    <div className="k-stack">
      <div className="k-grid">
        <Panel title="Inputs · Kaggle datasets">{d.io.datasets.length ? <div className="k-tags">{d.io.datasets.map((x) => <Tag key={x}>{x}</Tag>)}</div> : <None>none attached</None>}</Panel>
        <Panel title="Mounted at /kaggle/input">{d.io.mounted.length ? <div className="k-tags">{d.io.mounted.map((x) => <Tag key={x}>{x}</Tag>)}</div> : <None>nothing recorded</None>}</Panel>
        <Panel title="Secret references">{d.secrets.length ? <div className="k-tags">{d.secrets.map((x) => <Tag key={x} color="gold">{x}</Tag>)}</div> : <None>none</None>}<div className="k-note">Names only: kenv never stores secret values.</div></Panel>
      </div>
      <Panel title={`Outputs pulled back · ${d.io.outputs.length} file(s), ${human(total)}`} flush>
        <Table size="small" rowKey="path" columns={out} dataSource={d.io.outputs} pagination={{ pageSize: 20, hideOnSinglePage: true }} scroll={{ x: true }} locale={{ emptyText: "no outputs recorded yet" }} />
      </Panel>
      <Panel title={`Code snapshot · ${d.code.length} file(s)`} flush>
        <Table size="small" rowKey="path" pagination={{ pageSize: 10, hideOnSinglePage: true }} dataSource={d.code} scroll={{ x: true }}
          locale={{ emptyText: "no code snapshot (version never committed)" }}
          columns={[{ title: "File", dataIndex: "path", render: (p) => <Text className="mono">{p}</Text> },
            { title: "Size", dataIndex: "size", align: "right", render: (s, r) => (r.skipped ? <Tag>too big to copy</Tag> : <span className="num">{human(s)}</span>) },
            { title: "SHA-256", dataIndex: "sha256", render: (h) => <Hash h={h} /> }]} />
      </Panel>
    </div>
  );
}

function Deps({ d }) {
  const [q, setQ] = useState("");
  const all = Object.entries(d.dependencies.lock).map(([name, version]) => ({ name, version }));
  const rows = all.filter((r) => r.name.toLowerCase().includes(q.toLowerCase()));
  const declared = Object.entries(d.dependencies.declared || {});
  return (
    <div className="k-stack">
      <div className="k-toolbar">
        <Input.Search allowClear placeholder="Search packages" style={{ width: 260 }} value={q} onChange={(e) => setQ(e.target.value)} />
        <Text type="secondary">{rows.length} of {all.length} pinned package(s){d.manifest.python ? ` · Python ${d.manifest.python}` : ""}{d.manifest.docker_image ? ` · image ${d.manifest.docker_image}` : ""}</Text>
      </div>
      {declared.length ? <Alert type="info" showIcon message="Declared by hand" description={<div className="k-tags">{declared.map(([k, v]) => <Tag key={k}>{k} {String(v)}</Tag>)}</div>} /> : null}
      <Panel flush>
        <Table size="small" rowKey="name" dataSource={rows} pagination={{ pageSize: 25, hideOnSinglePage: true }}
          locale={{ emptyText: "the dependency lock is empty: no session has recorded packages for this version yet" }}
          columns={[{ title: "Package", dataIndex: "name", sorter: (a, b) => a.name.localeCompare(b.name) }, { title: "Version", dataIndex: "version", render: (v) => <Text className="mono">{v}</Text> }]} />
      </Panel>
    </div>
  );
}

function Mark({ text, q }) {
  if (!q) return text;
  const parts = text.split(new RegExp(`(${q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "i"));
  return parts.map((p, i) => (p.toLowerCase() === q.toLowerCase() ? <mark key={i}>{p}</mark> : p));
}

function Logs({ d, live }) {
  const [q, setQ] = useState(""); const [term, setTerm] = useState(""); const [errors, setErrors] = useState(false);
  const [follow, setFollow] = useState(false); const [limit, setLimit] = useState(300);
  useEffect(() => { const t = setTimeout(() => setTerm(q.trim()), 300); return () => clearTimeout(t); }, [q]);
  const res = useApi("logs", { v: d.version, q: term, errors: errors ? "1" : "0", limit }, true, follow ? 3000 : 0);
  const box = useRef(null);
  useEffect(() => { if (follow && box.current) box.current.scrollTop = box.current.scrollHeight; }, [res.data, follow]);
  const lines = res.data ? res.data.lines : [];
  return (
    <div className="k-stack">
      <div className="k-toolbar">
        <Input.Search allowClear placeholder="Search the log" style={{ width: 280 }} value={q} onChange={(e) => setQ(e.target.value)} />
        <label className="k-switch"><Switch size="small" checked={errors} onChange={setErrors} /> errors only</label>
        <label className="k-switch"><Switch size="small" checked={follow} onChange={setFollow} /> follow{live ? " (a session is running)" : ""}</label>
        {res.data && res.data.exists ? <Text type="secondary">{res.data.total} matching line(s){res.data.truncated ? " · newest 16 MB searched" : ""}</Text> : null}
      </div>
      <Fail error={res.error} />
      {res.data && !res.data.exists ? <Panel><None>No log for this version yet: logs are recorded while a session for it is online.</None></Panel> : (
        <div className="k-term mono" ref={box}>
          {res.data && res.data.older > 0 ? <div className="k-older"><Button size="small" onClick={() => setLimit(limit + 500)}>Load {Math.min(500, res.data.older)} older lines ({res.data.older} not shown)</Button></div> : null}
          {lines.map((l, i) => (
            <div key={i} className={`logrow${l.src === "error" || l.src === "stderr" ? " err" : ""}`}>
              <span className="logts">{l.ts ? l.ts.replace("T", " ").replace("Z", "").slice(5, 19) : ""}</span><span className="logsrc">{l.src}</span><span className="logtxt"><Mark text={l.text} q={term} /></span>
            </div>))}
          {res.data && lines.length === 0 ? <div className="k-older"><Text type="secondary">no lines</Text></div> : null}
        </div>)}
    </div>
  );
}

// ---------------------------------------------------------------- project pages
function Patch({ lines }) {
  return <pre className="patch mono">{lines.map((l, i) => <span key={i} className={l.startsWith("+++") || l.startsWith("---") || l.startsWith("@@") ? "hunk" : l[0] === "+" ? "add" : l[0] === "-" ? "del" : ""}>{l || " "}</span>)}</pre>;
}

function Diff({ rows }) {
  const names = rows.map((r) => ({ value: r.version, label: vlabel(r) }));
  const pool = rows.filter((r) => r.committed).length > 1 ? rows.filter((r) => r.committed) : rows;   // default: the two newest snapshots
  const [to, setTo] = useState(pool.length ? pool[pool.length - 1].version : null);
  const [from, setFrom] = useState(pool.length > 1 ? pool[pool.length - 2].version : null);
  const res = useApi("diff", { from, to }, !!(from && to && from !== to));
  return (
    <div className="k-stack">
      <div className="k-toolbar"><Select style={{ width: 220 }} options={names} value={from} onChange={setFrom} /><Text>→</Text><Select style={{ width: 220 }} options={names} value={to} onChange={setTo} /></div>
      {from === to ? <Alert type="info" showIcon message="Pick two different versions." /> : null}
      {from !== to ? <Wait q={res}>{(x) => (
        <div className="k-stack">
          {x.snapshots.some((s) => !s) ? <Alert type="warning" showIcon message="A version without a snapshot (never committed) is shown as an empty project; its recorded metrics still count." /> : null}
          <div className="k-stats">
            <Stat label="Files added" value={x.files.filter((f) => f.status === "added").length} tone="good" />
            <Stat label="Files changed" value={x.files.filter((f) => f.status === "modified").length} />
            <Stat label="Files removed" value={x.files.filter((f) => f.status === "removed").length} tone={x.files.some((f) => f.status === "removed") ? "bad" : ""} />
            <Stat label="Library changes" value={x.libs.length} />
          </div>
          <Panel title="Code">
            {x.files.length === 0 ? <None>identical</None> : (
              <Collapse size="small" items={x.files.map((f) => ({
                key: f.path,
                label: <span className="k-file"><Tag color={f.status === "added" ? "green" : f.status === "removed" ? "red" : "blue"}>{f.status}</Tag><Text className="mono">{f.path}</Text>{f.plus !== undefined ? <span className="k-pm"><b className="p">+{f.plus}</b> <b className="m">−{f.minus}</b></span> : null}</span>,
                children: f.binary ? <Text type="secondary">binary or too large to show</Text> : f.patch === null ? <Text type="secondary">only the first 40 files show a patch</Text> : <><Patch lines={f.patch} />{f.cut ? <Text type="secondary">patch cut at 400 lines</Text> : null}</>,
              }))} />)}
          </Panel>
          <div className="k-grid">
            <Panel title="Libraries" flush>
              <Table size="small" rowKey="name" pagination={{ pageSize: 8, hideOnSinglePage: true }} dataSource={x.libs} locale={{ emptyText: "identical" }}
                columns={[{ title: "Package", dataIndex: "name" }, { title: "Change", render: (_, r) => (r.from === null ? <Tag color="green">+ {r.to}</Tag> : r.to === null ? <Tag color="red">− {r.from}</Tag> : <Text className="mono">{r.from} → {r.to}</Text>) }]} />
            </Panel>
            <Panel title="Metrics" flush>
              <Table size="small" rowKey="name" pagination={false} dataSource={x.metrics} locale={{ emptyText: "none recorded" }}
                columns={[{ title: "Metric", dataIndex: "name" }, { title: x.from_label, dataIndex: "from", render: (v) => (v === null || v === undefined ? "-" : num(v)) },
                  { title: x.to_label, dataIndex: "to", render: (v) => (v === null || v === undefined ? "-" : num(v)) },
                  { title: "Δ", dataIndex: "delta", render: (v) => (v === null ? "" : <Text type={v < 0 ? "success" : v > 0 ? "danger" : undefined}>{v > 0 ? "+" : ""}{num(v)}</Text>) }]} />
              <div className="k-note" style={{ padding: "8px 12px" }}>Whether lower or higher is better depends on the metric.</div>
            </Panel>
            <Panel title="Inputs (datasets)">{x.inputs.added.length + x.inputs.removed.length === 0 ? <None>identical</None> : <div className="k-tags">{x.inputs.added.map((i) => <Tag color="green" key={i}>+ {i}</Tag>)}{x.inputs.removed.map((i) => <Tag color="red" key={i}>− {i}</Tag>)}</div>}</Panel>
          </div>
        </div>)}</Wait> : null}
    </div>
  );
}

function Quota({ q }) {
  if (!q) return <Panel><None>The quota estimate is not part of a single-version dashboard.</None></Panel>;
  return (
    <div className="k-stack">
      <Alert type="warning" showIcon message="Approximate" description={q.note} />
      <div className="k-stats">
        <Stat label="Used, rolling 7 days" value={`${q.used_h.toFixed(1)} h`} tone={q.pct >= 100 ? "bad" : q.pct >= Math.min(...q.warn) ? "warn" : ""}>
          <Progress percent={Math.min(100, Math.round(q.pct))} size="small" status={q.pct >= 100 ? "exception" : "normal"} />
        </Stat>
        <Stat label="Left" value={`${q.left_h.toFixed(1)} h`} sub={`of your own ${q.limit_h} h limit`} />
        <Stat label="Warnings at" value={q.warn.map((w) => `${w}%`).join(" · ")} sub="kenv quota set warn 80,95" />
        <Stat label="Projects counted" value={q.projects_counted} />
      </div>
      <Chart title="GPU hours per day (UTC), estimate" unit="h" data={q.days} x="day" keys={["hours"]} height={240} />
      <Text type="secondary">Change the limit in your terminal: <span className="mono">kenv quota set limit 30</span></Text>
    </div>
  );
}

function Ollama({ q }) {
  return (
    <Wait q={q}>{(o) => {
      const d = o.dataset;
      const models = (d && d.models) || [];
      const biggest = Math.max(1, ...models.map((m) => m.size || 0));
      const name = d ? d.ref.split("/")[1] : o.default_name;
      return (
        <div className="k-stack">
          {!d ? (
            <Panel title="No models dataset yet">
              <p>Ollama models are stored once as a private Kaggle dataset, so a dev session never downloads them again. Build one from your terminal:</p>
              <Cmd>kenv ollama dataset build --model qwen2.5-coder:7b</Cmd>
            </Panel>) : (<>
              <div className="k-stats">
                <Stat label="Dataset" value={<a className="mono k-ref" href={`https://www.kaggle.com/datasets/${d.ref}`} target="_blank" rel="noreferrer">{d.ref}</a>} sub={`updated ${ago(d.updated)}`} />
                <Stat label="Models" value={models.length} sub={`${models.filter((m) => m.source === "gguf").length} imported from GGUF`} />
                <Stat label="Packed size" value={human(d.tar_bytes)} sub={`ollama ${d.ollama_version || "?"}`} />
                <Stat label="Last upload" value={d.upload_method === "kernel" ? "from the kernel" : "via this machine"}
                  sub={d.upload_method === "kernel" ? "Kaggle Secrets worked" : "fallback: the tar was downloaded"} tone={d.upload_method === "kernel" ? "good" : "warn"} />
              </div>
              <Panel title="Models in the dataset" flush>
                <Table size="small" rowKey="name" pagination={false} dataSource={models} scroll={{ x: true }}
                  columns={[
                    { title: "Model", dataIndex: "name", render: (n) => <Text className="mono" strong copyable={{ text: n }}>{n}</Text> },
                    { title: "Size", dataIndex: "size", width: "32%", render: (s) => <div className="k-size"><div className="bar"><i style={{ width: `${(100 * (s || 0)) / biggest}%` }} /></div><span className="num">{human(s)}</span></div> },
                    { title: "Params", dataIndex: "parameter_size" },
                    { title: "Quant", dataIndex: "quantization", render: (x) => (x ? <Tag>{x}</Tag> : null) },
                    { title: "Family", dataIndex: "family" },
                    { title: "Source", dataIndex: "source", render: (s) => <Tag color={s === "gguf" ? "gold" : s === "pull" ? "purple" : undefined}>{s === "gguf" ? "local GGUF" : s === "pull" ? "ollama pull" : s}</Tag> },
                  ]} />
              </Panel></>)}
          <Panel title="Dev session (kenv ollama serve)" extra={o.serve && o.serve.running ? <span className="k-live"><i /> running</span> : null}>
            {!o.serve ? <None>Not started yet. Start one with <span className="mono">kenv ollama serve --model {models.length ? models[0].name : "qwen2.5-coder:7b"}</span></None> : (
              <div className="k-stack" style={{ gap: 8 }}>
                <div className="k-tags">
                  <Tag icon={<RobotOutlined />}>{o.serve.model}</Tag><Tag color="purple">{(o.serve.gpu || "").toUpperCase()}</Tag>
                  <Tag>ctx {o.serve.ctx}</Tag><Text type="secondary">{o.serve.running ? `started ${ago(o.serve.started)}` : `ended ${ago(o.serve.ended)}${o.serve.ended_by ? ` (${o.serve.ended_by})` : ""}`}</Text>
                </div>
                {o.serve.running && o.serve.url ? (<>
                  <div className="k-note">Base URL for Cline (provider Ollama, "Use custom base URL"):</div>
                  <Cmd>{o.serve.url}</Cmd>
                  <Alert type="warning" showIcon message="Anyone with this URL can use the server while the session runs. Do not share it." />
                </>) : <None>No live URL: the session has ended. A new session gets a new URL.</None>}
              </div>)}
          </Panel>
          <div className="k-grid-2">
            <Panel title="Builds" flush>
              <Table size="small" rowKey={(r) => r.sid || r.start} pagination={{ pageSize: 8, hideOnSinglePage: true }} dataSource={o.builds} locale={{ emptyText: "no builds logged in this project" }}
                columns={[
                  { title: "Started", dataIndex: "start", render: (t) => <Tooltip title={when(t)}>{ago(t)}</Tooltip> },
                  { title: "Took", dataIndex: "duration_s", align: "right", render: (s) => <span className="num">{dur(s)}</span> },
                  { title: "Result", dataIndex: "status", render: (s, r) => <Tooltip title={r.error}><Tag color={s === "ok" ? "green" : s === "running" ? "blue" : "red"}>{s || r.ended_by || r.state}</Tag></Tooltip> },
                  { title: "Logged in", dataIndex: "version" },
                ]} />
            </Panel>
            <Panel title="Commands">
              <div className="k-note">Add a model (a new dataset version keeps the ones already in it):</div>
              <Cmd>{`kenv ollama dataset build --model llama3.2:3b --name ${name}`}</Cmd>
              <div className="k-note">Import a GGUF from this machine:</div>
              <Cmd>{"kenv ollama dataset add-gguf ./model.gguf --name my-model"}</Cmd>
              <div className="k-note">Show what is in it:</div>
              <Cmd>kenv ollama dataset</Cmd>
              <div className="k-note">Start a GPU dev session for Cline:</div>
              <Cmd>{`kenv ollama serve --model ${models.length ? models[0].name : "qwen2.5-coder:7b"} --gpu t4 --ctx 16384`}</Cmd>
              {o.builder ? <div className="k-note">Builder kernel: <a className="mono" href={`https://www.kaggle.com/code/${o.builder}`} target="_blank" rel="noreferrer">{o.builder}</a></div> : null}
            </Panel>
          </div>
          {Object.keys(o.gguf_sources || {}).length ? (
            <Panel title="GGUF source datasets">
              <div className="k-tags">{Object.entries(o.gguf_sources).map(([m, r]) => <Tag key={m}><b>{m}</b> ← {r}</Tag>)}</div>
            </Panel>) : null}
        </div>);
    }}</Wait>
  );
}

// ---------------------------------------------------------------- shell
const PAGES = [
  { group: "Project", key: "overview", label: "Overview", icon: <DashboardOutlined /> },
  { group: "Project", key: "diff", label: "Diff", icon: <DiffOutlined />, multi: true },
  { group: "Version", key: "sessions", label: "Sessions", icon: <FieldTimeOutlined />, v: true },
  { group: "Version", key: "runs", label: "Runs & metrics", icon: <LineChartOutlined />, v: true },
  { group: "Version", key: "resources", label: "Resources", icon: <ThunderboltOutlined />, v: true },
  { group: "Version", key: "io", label: "I/O map", icon: <ApartmentOutlined />, v: true },
  { group: "Version", key: "deps", label: "Dependencies", icon: <AppstoreOutlined />, v: true },
  { group: "Version", key: "logs", label: "Logs", icon: <FileSearchOutlined />, v: true },
  { group: "Account", key: "quota", label: "GPU quota", icon: <CloudServerOutlined />, multi: true },
  { group: "Account", key: "ollama", label: "Ollama", icon: <RobotOutlined /> },
];

function Nav({ ov, page, go, quota, ollama }) {
  const groups = [...new Set(PAGES.map((p) => p.group))];
  return (
    <nav className="k-nav">
      <div className="k-brand"><img src="/logo.svg" alt="" /><div><b>kenv</b><small>console</small></div></div>
      {groups.map((g) => (
        <div key={g} className="k-nav-group">
          <div className="k-nav-label">{g}</div>
          {PAGES.filter((p) => p.group === g && !(ov.only && p.multi)).map((p) => (
            <button type="button" key={p.key} className={`k-nav-item ${page === p.key ? "on" : ""}`} onClick={() => go(p.key)}>
              {p.icon}<span>{p.label}</span>
              {p.key === "ollama" && ollama ? <i className="k-badge">{ollama}</i> : null}
            </button>))}
        </div>))}
      <div className="k-nav-foot">
        {quota ? (
          <Tooltip title="GPU hours this week, estimated from kenv's own session logs" placement="right">
            <div className="k-meter">
              <div className="t"><span>GPU week</span><b>{quota.used_h.toFixed(1)} / {quota.limit_h} h</b></div>
              <div className="bar"><i className={quota.pct >= 100 ? "bad" : quota.pct >= Math.min(...quota.warn) ? "warn" : ""} style={{ width: `${Math.min(100, quota.pct)}%` }} /></div>
            </div>
          </Tooltip>) : null}
        <div className="k-ver">kenv {ov.kenv}</div>
      </div>
    </nav>
  );
}

function Rail({ rows, version, active, pick }) {
  const [q, setQ] = useState("");
  const shown = [...rows].reverse().filter((r) => !q || `${r.version} ${r.name || ""} ${r.branch} ${(r.tags || []).join(" ")}`.toLowerCase().includes(q.toLowerCase()));
  return (
    <aside className="k-rail">
      <div className="k-rail-head"><span>Versions</span><Text type="secondary">{rows.length}</Text></div>
      {rows.length > 6 ? <div style={{ padding: "0 10px 8px" }}><Input size="small" allowClear placeholder="Filter" value={q} onChange={(e) => setQ(e.target.value)} /></div> : null}
      <div className="k-rail-list">
        {shown.map((r) => {
          const m = Object.entries(r.metrics || {})[0];
          return (
            <button type="button" key={r.version} className={`k-vitem ${r.version === version ? "on" : ""}`} onClick={() => pick(r.version)}>
              <div className="l1"><b>{r.version}</b>{r.name ? <span className="nm">{r.name}</span> : null}{r.version === active ? <i className="k-dot" title="active" /> : null}</div>
              <div className="l2"><BranchesOutlined /> {r.branch}<span>·</span>{ago(r.last_used)}{m ? <><span>·</span>{m[0]} {num(m[1])}</> : null}</div>
              {(r.tags || []).length ? <div className="l3">{r.tags.map((t) => <em key={t}>{t}</em>)}</div> : null}
            </button>);
        })}
      </div>
    </aside>
  );
}

function Dashboard({ mode, setMode }) {
  const ov = useApi("overview", {}, true, 15000);
  const rows = ov.data ? ov.data.versions : [];
  const hash = decodeURIComponent(window.location.hash.replace(/^#\/?/, "")).split("/");
  const known = PAGES.some((p) => p.key === hash[0]) ? hash[0] : hash[0] === "versions" ? "overview" : "overview";
  const [page, setPage] = useState(known);
  const [sel, setSel] = useState(hash[1] || null);
  const [drawer, setDrawer] = useState(false);
  const version = sel && rows.some((r) => r.version === sel) ? sel : ov.data ? (ov.data.only || ov.data.active || (rows.length ? rows[rows.length - 1].version : null)) : null;
  useEffect(() => { window.history.replaceState(null, "", `#/${page}${version ? "/" + version : ""}`); }, [page, version]);
  const meta = PAGES.find((p) => p.key === page) || PAGES[0];
  const det = useApi("version", { v: version }, !!version && !!meta.v, 15000);
  const quotaQ = useApi("quota", {}, !!(ov.data && !ov.data.only), 60000);
  const olQ = useApi("ollama", {}, !!ov.data, 30000);
  const go = useCallback((p) => { setPage(p); setDrawer(false); }, []);
  const pick = useCallback((v, p) => { if (v) setSel(v); if (p) setPage(p); }, []);
  if (ov.error) return <div style={{ padding: 24 }}><Fail error={ov.error} /></div>;
  if (!ov.data) return <div className="k-center" style={{ minHeight: "100vh" }}><Spin size="large" /></div>;
  const o = ov.data;
  const quota = quotaQ.data;
  const nModels = olQ.data && olQ.data.dataset ? (olQ.data.dataset.models || []).length : 0;
  const cur = rows.find((r) => r.version === version);
  const panel = (fn) => <Wait q={det}>{(d) => (<><Fail error={d.core_error} />{fn(d)}</>)}</Wait>;
  const body = {
    overview: () => <Overview ov={o} rows={rows} version={version} pick={pick} quota={quota} ollama={olQ.data} />,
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
  const nav = <Nav ov={o} page={page} go={go} quota={quota} ollama={nModels} />;
  return (
    <div className={`k-shell ${meta.v ? "with-rail" : ""}`}>
      <div className="k-nav-wrap">{nav}</div>
      <Drawer open={drawer} onClose={() => setDrawer(false)} placement="left" width={232} styles={{ body: { padding: 0 } }} closable={false}>{nav}</Drawer>
      {meta.v && rows.length ? <Rail rows={rows} version={version} active={o.active} pick={(v) => setSel(v)} /> : null}
      <main className="k-main">
        <header className="k-top">
          <Button className="k-burger" type="text" icon={<MenuOutlined />} onClick={() => setDrawer(true)} aria-label="Menu" />
          <div className="k-crumb">
            <span className="proj">{o.project}</span>
            <span className="sep">/</span><span className="pg">{meta.label}</span>
            {meta.v && cur ? <><span className="sep">/</span><span className="ver">{vlabel(cur)}</span></> : null}
          </div>
          <span className="k-branch"><BranchesOutlined /> {o.branch}</span>
          {o.live ? <span className="k-live"><i /> session running</span> : null}
          {o.only ? <Tag color="gold">single version view</Tag> : null}
          <span className="grow" />
          {meta.v && rows.length ? (
            <Select className="k-vsel" size="small" style={{ minWidth: 180 }} value={version} onChange={setSel} disabled={!!o.only}
              options={[...rows].reverse().map((r) => ({ value: r.version, label: vlabel(r) + (r.active ? " · active" : "") }))} />) : null}
          <Segmented size="small" value={mode} onChange={setMode} options={[{ label: "Auto", value: "auto" }, { label: "Light", value: "light" }, { label: "Dark", value: "dark" }]} />
          <Tooltip title="Reload"><Button size="small" type="text" icon={<ReloadOutlined />} onClick={() => { ov.reload(); det.reload(); quotaQ.reload(); olQ.reload(); }} /></Tooltip>
        </header>
        <div className="k-page">
          {rows.length === 0 && page !== "ollama" && page !== "quota" ? <Panel><Empty description="No versions yet: `kenv init` creates v1." /></Panel> : body()}
        </div>
      </main>
    </div>
  );
}

function App() {
  const mq = useMemo(() => window.matchMedia("(prefers-color-scheme: dark)"), []);
  const [sys, setSys] = useState(mq.matches);
  const [mode, setModeRaw] = useState(store.get("kenv-ui-theme", "auto"));
  useEffect(() => { const f = (e) => setSys(e.matches); mq.addEventListener("change", f); return () => mq.removeEventListener("change", f); }, [mq]);
  const dark = mode === "dark" || (mode === "auto" && sys);
  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; }, [dark]);
  const setMode = (m) => { setModeRaw(m); store.set("kenv-ui-theme", m); };
  return (
    <ConfigProvider theme={{
      algorithm: dark ? theme.darkAlgorithm : theme.defaultAlgorithm,
      token: { colorPrimary: dark ? "#8b8cf8" : "#5b5bd6", colorLink: dark ? "#8b8cf8" : "#5b5bd6", colorInfo: dark ? "#8b8cf8" : "#5b5bd6", borderRadius: 6, fontSize: 13, colorBgContainer: dark ? "#161a23" : "#ffffff", colorBgLayout: dark ? "#0f1218" : "#f6f7fb" },
      components: { Table: { headerBg: "transparent", cellPaddingBlockSM: 7 }, Tag: { defaultBg: "transparent" } },
    }}>
      <Dashboard mode={mode} setMode={setMode} />
    </ConfigProvider>
  );
}

createRoot(document.getElementById("root")).render(<App />);
