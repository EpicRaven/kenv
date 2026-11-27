// The pages of the workspace. Each one renders what the local `kenv ui` server reads from .kenv/ (read-only).
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "./icons.jsx";
import { Chart } from "./charts.jsx";
import { UPLOADS, ago, dur, human, isGpu, num, plural, useApi, when } from "./lib.js";
import {
  Branch, Cmd, Empty, Fail, Hash, Mark, Meter, Metric, Notice, Pane, Readout, Readouts, Search, Select, State, Switch, Table,
  Tag, Tags, Wait,
} from "./ui.jsx";

const vlabel = (r) => (r.name ? `${r.version} ${r.name}` : r.version);
const quotaTone = (q) => (q.pct >= 100 ? "bad" : q.pct >= Math.min(...q.warn) ? "warn" : "");
const Metrics = ({ m }) => Object.entries(m || {}).map(([k, v]) => <Metric key={k} name={k} value={num(v)} />);

// ---------------------------------------------------------------- overview
function Lineage({ ov, version, pick }) {
  return (
    <div className="lineage">
      {ov.branches.map((b) => (
        <div className="lane" key={b.name}>
          <div className="lname">
            <Branch name={b.name} />
            <small>{b.name === ov.branch ? "current branch" : b.parent ? `from ${b.parent}` : ""}</small>
          </div>
          <div className="nodes">
            {b.versions.length ? b.versions.map((v, i) => (
              <React.Fragment key={v}>
                {i ? <span className="link" /> : null}
                <button type="button" className={`node ${v === version ? "sel" : ""} ${v === ov.active ? "active" : ""}`}
                  title={v === ov.active ? `${v} (active)` : v} onClick={() => pick(v, "sessions")}>{v}</button>
              </React.Fragment>)) : <span className="dim">no commits yet</span>}
          </div>
        </div>))}
    </div>
  );
}

export function Overview({ ov, live, rows, version, pick, quota, ollama }) {
  const sessions = rows.reduce((a, r) => a + (r.sessions || 0), 0);
  const total = rows.reduce((a, r) => a + (r.total_s || 0), 0);
  const act = rows.find((r) => r.version === ov.active);
  const ds = ollama && ollama.dataset;
  const cols = [
    { title: "Version", render: (r) => <span className="vcell"><b>{r.version}</b>{r.name ? <span className="dim">{r.name}</span> : null}</span>, sort: (a, b) => Number(a.version.slice(1)) - Number(b.version.slice(1)) },
    { title: "Labels", render: (r) => <Tags>{r.active ? <State tone="good">active</State> : null}{r.tags.map((x) => <Tag key={x} icon="tag">{x}</Tag>)}{r.auto ? <Tag>auto-save</Tag> : null}</Tags> },
    { title: "Branch", render: (r) => <Branch name={r.branch} /> },
    { title: "Message", render: (r) => r.message || (r.committed ? "" : <span className="dim">never committed</span>) },
    { title: "Sessions", align: "right", key: "sessions", sort: (a, b) => (a.sessions || 0) - (b.sessions || 0) },
    { title: "Time", align: "right", render: (r) => dur(r.total_s), sort: (a, b) => (a.total_s || 0) - (b.total_s || 0) },
    { title: "Last used", render: (r) => <span title={when(r.last_used)}>{ago(r.last_used)}</span>, sort: (a, b) => String(a.last_used || "").localeCompare(String(b.last_used || "")) },
    { title: "Metrics", render: (r) => <Tags><Metrics m={r.metrics} /></Tags> },
  ];
  return (
    <div className="stack">
      <Readouts>
        <Readout label="Versions" value={rows.length} sub={`${plural(ov.branches.length, "branch", "branches")}, ${plural(ov.tags.length, "tag")}`} />
        <Readout label="Sessions" value={sessions} sub={live ? "one running now" : "none running"} tone={live ? "live" : ""} />
        <Readout label="Kernel time" value={dur(total)} sub="across all versions" />
        {quota ? (
          <Readout label="GPU this week" value={`${quota.used_h.toFixed(1)} h`} sub={`of ${quota.limit_h} h, an estimate`}>
            <Meter pct={quota.pct} tone={quotaTone(quota)} label="GPU hours used this week" />
          </Readout>) : <Readout label="GPU this week" value="-" sub="not shown for a single version" />}
      </Readouts>
      <div className="cols-2">
        <Pane title="Active version" extra={act ? <button type="button" className="link" onClick={() => pick(act.version, "sessions")}>Open workspace</button> : null}>
          {act ? (
            <div className="summary">
              <div className="big">{act.version}{act.name ? <span>{act.name}</span> : null}</div>
              <Tags><Branch name={act.branch} />{act.accelerator ? <Tag>{act.accelerator}</Tag> : null}{act.tags.map((t) => <Tag key={t} icon="tag">{t}</Tag>)}</Tags>
              <p className="dim">{act.message || "No commit message"}. Last used {ago(act.last_used)}.</p>
              <Tags><Metrics m={act.metrics} /></Tags>
            </div>) : <Empty>No active version. Run <code>kenv init</code> to create v1.</Empty>}
        </Pane>
        <Pane title="Ollama models" extra={<button type="button" className="link" onClick={() => pick(null, "ollama")}>Open Ollama</button>}>
          {ds ? (
            <div className="summary">
              <code className="ref">{ds.ref}</code>
              <Tags>{(ds.models || []).map((m) => <Tag key={m.name} icon="ollama" mono>{m.name}</Tag>)}</Tags>
              <p className="dim">{plural((ds.models || []).length, "model")}, {human(ds.tar_bytes)}, updated {ago(ds.updated)}. {ds.store === "kernel-output" ? "Kept on Kaggle as the builder's output." : "Stored as a private Kaggle dataset."}</p>
            </div>) : <Empty>No models stored yet. Build them on Kaggle with <code>kenv ollama dataset build --model qwen2.5-coder:7b</code></Empty>}
        </Pane>
      </div>
      <Pane title="Branches"><Lineage ov={ov} version={version} pick={pick} /></Pane>
      <Pane title="All versions" flush>
        <Table rowKey="version" cols={cols} rows={[...rows].reverse()} onRow={(r) => pick(r.version, "sessions")} isSelected={(r) => r.version === version} />
      </Pane>
    </div>
  );
}

// ---------------------------------------------------------------- version pages
const KIND = { "ollama-build": "Ollama build", "ollama-serve": "Ollama serve" };

function SessionBars({ sessions }) {
  const max = Math.max(1, ...sessions.map((s) => s.duration_s || 0));
  return (
    <div className="sbars">
      {[...sessions].reverse().map((s) => (
        <div className="row" key={s.sid || s.start}>
          <div className="when">
            <div>{when(s.start)}</div>
            <small>{s.state === "running" ? <State tone="live">running now</State> : s.state === "lost" ? <State tone="warn">lost</State> : (s.ended_by || "ended")}{s.estimated ? ", end estimated" : ""}</small>
          </div>
          <div className="track" title={`${dur(s.duration_s)} on ${isGpu(s.gpu) ? "GPU " + s.gpu : "CPU"}`}>
            <i className={isGpu(s.gpu) ? "gpu" : "cpu"} style={{ width: `${Math.max(1.5, (100 * (s.duration_s || 0)) / max)}%` }} />
            <span className="num">{dur(s.duration_s)}</span>
          </div>
          <div className="meta">
            {KIND[s.kind] ? <Tag icon="ollama">{KIND[s.kind]}</Tag> : null}
            <Tag>{isGpu(s.gpu) ? `GPU ${s.gpu}` : "CPU"}</Tag>
            {(s.gpu_log || []).length ? <Tag title="Accelerator switches during the session">{plural(s.gpu_log.length, "switch", "switches")}</Tag> : null}
          </div>
        </div>))}
    </div>
  );
}

export function Sessions({ d }) {
  const total = d.sessions.reduce((a, s) => a + (s.duration_s || 0), 0);
  const gpu = d.sessions.filter((s) => isGpu(s.gpu)).reduce((a, s) => a + (s.duration_s || 0), 0);
  const live = d.sessions.some((s) => s.state === "running");
  return (
    <div className="stack">
      <Readouts>
        <Readout label="Sessions" value={d.sessions.length} sub={live ? "one running now" : "all ended"} tone={live ? "live" : ""} />
        <Readout label="Total time" value={dur(total)} />
        <Readout label="On a GPU" value={dur(gpu)} sub={total ? `${Math.round((100 * gpu) / total)}% of the time` : ""} />
        <Readout label="Longest" value={dur(Math.max(0, ...d.sessions.map((s) => s.duration_s || 0)))} />
      </Readouts>
      <Pane title="Sessions" hint="newest first" extra={<span className="legend"><i className="gpu" />GPU<i className="cpu" />CPU</span>}>
        {d.sessions.length === 0 ? <Empty>No sessions in this version yet. Start one with <code>kenv init</code>.</Empty> : <SessionBars sessions={d.sessions} />}
      </Pane>
    </div>
  );
}

export function Runs({ d, rows }) {
  const metricNames = Object.keys(d.metrics || {});
  const across = useMemo(() => {
    const names = [...new Set(rows.flatMap((r) => Object.entries(r.metrics || {}).filter(([, v]) => typeof v === "number").map(([k]) => k)))];
    return names.map((n) => ({ n, data: rows.filter((r) => typeof (r.metrics || {})[n] === "number").map((r) => ({ version: r.version, label: r.name, [n]: r.metrics[n] })) }));
  }, [rows]);
  const within = useMemo(() => {
    const by = {};
    [...d.runs].filter((r) => r.kind === "metric" && typeof r.value === "number").reverse().forEach((r) => { (by[r.name] = by[r.name] || []).push({ n: by[r.name].length + 1, label: r.id, value: r.value }); });
    return Object.entries(by);
  }, [d]);
  const cols = [
    { title: "Run", key: "id", mono: true, width: 76 },
    { title: "Kind", render: (r) => <Tag>{KIND[r.kind] || r.kind}</Tag> },
    { title: "Label", render: (r) => (r.kind === "metric" ? `${r.name} = ${num(r.value)}` : r.label) },
    { title: "Status", render: (r) => <State tone={r.status === "failed" ? "bad" : "good"} title={r.error}>{r.status}</State> },
    { title: "Started", render: (r) => when(r.started), sort: (a, b) => String(a.started || "").localeCompare(String(b.started || "")) },
    { title: "Duration", align: "right", render: (r) => (r.duration_s === undefined ? "" : dur(r.duration_s)), sort: (a, b) => (a.duration_s || 0) - (b.duration_s || 0) },
    { title: "RAM peak", align: "right", render: (r) => (r.ram_peak_gb === undefined ? "" : `${r.ram_peak_gb} GB`) },
    { title: "VRAM peak", align: "right", render: (r) => (r.vram_peak_gb === undefined ? "" : `${r.vram_peak_gb} GB`) },
  ];
  return (
    <div className="stack">
      <Pane title="Metrics of this version">
        {metricNames.length ? <Tags><Metrics m={d.metrics} /></Tags> : <Empty>None recorded. Add one from your code with <code>kenv.metric("auc", 0.93)</code></Empty>}
      </Pane>
      {across.length ? <div className="grid">{across.map((c) => <Chart key={c.n} kind="line" title={c.n} hint="across versions" data={c.data} x="version" y={c.n} />)}</div> : null}
      {within.length ? <div className="grid">{within.map(([n, data]) => <Chart key={n} kind="line" title={`${n} in ${d.version}`} hint="by run" data={data} x="n" y="value" />)}</div> : null}
      <Pane title="Run history" flush>
        <Table rowKey="id" cols={cols} rows={d.runs} page={15} empty="No runs recorded yet. `kenv run train.py` records one." />
      </Pane>
    </div>
  );
}

export function Resources({ d, rows }) {
  const per = (key) => rows.filter((r) => r.resources && r.resources[key] !== undefined).map((r) => ({ version: r.version, label: r.name, [key]: r.resources[key] }));
  const timed = d.runs.filter((r) => r.kind === "timed").reverse().map((r) => ({ ...r, run: r.id }));
  const res = d.resources || {};
  const v = (x, u) => (x === undefined || x === null ? "-" : `${x} ${u}`);
  return (
    <div className="stack">
      <Readouts className="five">
        <Readout label="RAM peak" value={v(res.ram_peak_gb, "GB")} />
        <Readout label="VRAM peak" value={v(res.vram_peak_gb, "GB")} />
        <Readout label="CPU peak" value={v(res.cpu_peak_pct, "%")} />
        <Readout label="Disk peak" value={v(res.disk_peak_gb, "GB")} />
        <Readout label="Runtime" value={v(res.runtime_min, "min")} sub="last session" />
      </Readouts>
      {rows.length > 1 ? (<>
        <h4 className="sub">Across versions</h4>
        <div className="grid">
          <Chart title="RAM peak" unit="GB" data={per("ram_peak_gb")} x="version" y="ram_peak_gb" />
          <Chart title="VRAM peak" unit="GB" data={per("vram_peak_gb")} x="version" y="vram_peak_gb" />
          <Chart title="CPU peak" unit="%" data={per("cpu_peak_pct")} x="version" y="cpu_peak_pct" />
          <Chart title="Disk peak" unit="GB" data={per("disk_peak_gb")} x="version" y="disk_peak_gb" />
          <Chart title="Runtime" unit="min" data={per("runtime_min")} x="version" y="runtime_min" />
        </div></>) : null}
      <h4 className="sub">Timed runs in {d.version}<span className="dim">measured with kenv.time_start and kenv.time_end</span></h4>
      {timed.length === 0 ? <Pane><Empty>No timed runs in this version. Wrap a block in <code>with kenv.timed("fit"):</code> to measure it.</Empty></Pane> : (
        <div className="grid">
          <Chart title="RAM peak" unit="GB" data={timed} x="run" y="ram_peak_gb" />
          <Chart title="VRAM peak" unit="GB" data={timed} x="run" y="vram_peak_gb" />
          <Chart title="CPU average" unit="%" data={timed} x="run" y="cpu_avg_pct" />
          <Chart title="Disk change" unit="MB" data={timed} x="run" y="disk_delta_mb" />
          <Chart title="Duration" unit="s" data={timed} x="run" y="duration_s" />
        </div>)}
    </div>
  );
}

export function IO({ d }) {
  const total = d.io.outputs.reduce((a, o) => a + (o.size || 0), 0);
  const size = (a, b) => (a.size || 0) - (b.size || 0);
  return (
    <div className="stack">
      <div className="grid">
        <Pane title="Kaggle datasets attached">{d.io.datasets.length ? <Tags>{d.io.datasets.map((x) => <Tag key={x} icon="dataset" mono>{x}</Tag>)}</Tags> : <Empty>None attached. Upload a folder once with <code>kenv data push data/</code></Empty>}</Pane>
        <Pane title="Mounted at /kaggle/input">{d.io.mounted.length ? <Tags>{d.io.mounted.map((x) => <Tag key={x} mono>{x}</Tag>)}</Tags> : <Empty>Nothing recorded</Empty>}</Pane>
        <Pane title="Secrets the code reads">{d.secrets.length ? <Tags>{d.secrets.map((x) => <Tag key={x} icon="key" mono>{x}</Tag>)}</Tags> : <Empty>None</Empty>}<p className="note">Names only. kenv never stores secret values.</p></Pane>
      </div>
      <Pane title="Outputs pulled back" hint={`${plural(d.io.outputs.length, "file")}, ${human(total)}`} flush>
        <Table rowKey="path" page={20} rows={d.io.outputs} empty="No outputs recorded yet"
          cols={[{ title: "File", key: "path", mono: true }, { title: "Size", align: "right", render: (r) => human(r.size), sort: size }, { title: "SHA-256", render: (r) => <Hash h={r.sha256} /> }]} />
      </Pane>
      <Pane title="Code snapshot" hint={plural(d.code.length, "file")} flush>
        <Table rowKey="path" page={10} rows={d.code} empty="No code snapshot. This version was never committed."
          cols={[{ title: "File", key: "path", mono: true }, { title: "Size", align: "right", render: (r) => (r.skipped ? "too big to copy" : human(r.size)), sort: size }, { title: "SHA-256", render: (r) => <Hash h={r.sha256} /> }]} />
      </Pane>
    </div>
  );
}

export function Deps({ d }) {
  const [q, setQ] = useState("");
  const all = Object.entries(d.dependencies.lock).map(([name, version]) => ({ name, version }));
  const rows = all.filter((r) => r.name.toLowerCase().includes(q.toLowerCase()));
  const declared = Object.entries(d.dependencies.declared || {});
  return (
    <div className="stack">
      <div className="toolbar">
        <Search placeholder="Search packages" value={q} onChange={setQ} />
        <span className="dim">{rows.length} of {plural(all.length, "pinned package")}</span>
        {d.manifest.python ? <Tag>Python {d.manifest.python}</Tag> : null}
        {d.manifest.docker_image ? <Tag mono>{d.manifest.docker_image}</Tag> : null}
      </div>
      {declared.length ? <Notice title="Declared by hand"><Tags>{declared.map(([k, v]) => <Tag key={k} mono>{k} {String(v)}</Tag>)}</Tags></Notice> : null}
      <Pane flush>
        <Table rowKey="name" page={25} rows={rows} empty="The dependency lock is empty. A session records the packages of this version."
          cols={[{ title: "Package", key: "name", sort: (a, b) => a.name.localeCompare(b.name) }, { title: "Version", key: "version", mono: true }]} />
      </Pane>
    </div>
  );
}

export function Logs({ d, live }) {
  const [q, setQ] = useState(""); const [term, setTerm] = useState(""); const [errors, setErrors] = useState(false);
  const [follow, setFollow] = useState(false); const [limit, setLimit] = useState(300);
  useEffect(() => { const t = setTimeout(() => setTerm(q.trim()), 300); return () => clearTimeout(t); }, [q]);
  const res = useApi("logs", { v: d.version, q: term, errors: errors ? "1" : "0", limit }, true, follow ? 3000 : 0);
  const box = useRef(null);
  useEffect(() => { if (follow && box.current) box.current.scrollTop = box.current.scrollHeight; }, [res.data, follow]);
  const lines = res.data ? res.data.lines : [];
  return (
    <div className="stack fill">
      <div className="toolbar">
        <Search placeholder="Search the log" value={q} onChange={setQ} width={280} />
        <Switch checked={errors} onChange={setErrors}>Errors only</Switch>
        <Switch checked={follow} onChange={setFollow}>Follow{live ? " the running session" : ""}</Switch>
        {res.data && res.data.exists ? <span className="dim">{plural(res.data.total, "matching line")}{res.data.truncated ? ", newest 16 MB searched" : ""}</span> : null}
      </div>
      <Fail error={res.error} />
      {res.data && !res.data.exists ? <Pane><Empty>No log for this version yet. Logs are recorded while one of its sessions is online.</Empty></Pane> : (
        <div className="term">
          <div className="term-bar"><Icon name="logs" size={14} /><span>{errors ? "errors.log" : "run.log"}</span><span className="dim">.kenv/{d.version}/logs</span></div>
          <div className="term-body" ref={box} tabIndex={0}>
            {res.data && res.data.older > 0 ? <div className="older"><button type="button" className="btn" onClick={() => setLimit(limit + 500)}>Load {Math.min(500, res.data.older)} older lines</button><span className="dim">{res.data.older} not shown</span></div> : null}
            {lines.map((l, i) => (
              <div key={i} className={`logrow${l.src === "error" || l.src === "stderr" ? " err" : ""}`}>
                <span className="ts">{l.ts ? l.ts.replace("T", " ").replace("Z", "").slice(5, 19) : ""}</span><span className="src">{l.src}</span><span className="txt"><Mark text={l.text} q={term} /></span>
              </div>))}
            {res.data && lines.length === 0 ? <div className="older"><span className="dim">No lines match</span></div> : null}
          </div>
        </div>)}
    </div>
  );
}

// ---------------------------------------------------------------- project pages
function Patch({ lines }) {
  let a = 0, b = 0;
  return (
    <div className="patch" role="table" aria-label="Changes">
      {lines.map((l, i) => {
        const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)/.exec(l);
        if (hunk) { a = Number(hunk[1]); b = Number(hunk[2]); return <div key={i} className="pl hunk"><span /><span /><code>{l}</code></div>; }
        if (l.startsWith("+++") || l.startsWith("---")) return null;
        const kind = l[0] === "+" ? "add" : l[0] === "-" ? "del" : "";
        const la = kind === "add" ? "" : a++, lb = kind === "del" ? "" : b++;
        return <div key={i} className={`pl ${kind}`}><span>{la}</span><span>{lb}</span><code>{l || " "}</code></div>;
      })}
    </div>
  );
}

export function Diff({ rows }) {
  const names = rows.map((r) => ({ value: r.version, label: vlabel(r) }));
  const pool = rows.filter((r) => r.committed).length > 1 ? rows.filter((r) => r.committed) : rows;   // default: the two newest snapshots
  const [to, setTo] = useState(pool.length ? pool[pool.length - 1].version : null);
  const [from, setFrom] = useState(pool.length > 1 ? pool[pool.length - 2].version : null);
  const res = useApi("diff", { from, to }, !!(from && to && from !== to));
  const tone = { added: "good", removed: "bad", modified: "" };
  return (
    <div className="stack">
      <div className="toolbar">
        <Select label="Compare from" options={names} value={from} onChange={setFrom} />
        <span className="dim">compared with</span>
        <Select label="Compare to" options={names} value={to} onChange={setTo} />
      </div>
      {from === to ? <Notice title="Pick two different versions to compare." /> : null}
      {from !== to ? <Wait q={res}>{(x) => (
        <div className="stack">
          {x.snapshots.some((s) => !s) ? <Notice tone="warn" title="One of these versions was never committed.">It is compared as an empty project. Its recorded metrics still count.</Notice> : null}
          <Readouts>
            <Readout label="Files added" value={x.files.filter((f) => f.status === "added").length} />
            <Readout label="Files changed" value={x.files.filter((f) => f.status === "modified").length} />
            <Readout label="Files removed" value={x.files.filter((f) => f.status === "removed").length} />
            <Readout label="Library changes" value={x.libs.length} />
          </Readouts>
          <Pane title="Code" flush>
            {x.files.length === 0 ? <Empty>Identical</Empty> : x.files.map((f, i) => (
              <details className="file" key={f.path} open={i < 3 && !!f.patch}>
                <summary>
                  <Icon name="right" size={12} className="chev" />
                  <State tone={tone[f.status]}>{f.status}</State>
                  <code>{f.path}</code>
                  {f.plus !== undefined ? <span className="pm"><b className="p">+{f.plus}</b><b className="m">-{f.minus}</b></span> : null}
                </summary>
                {f.binary ? <p className="note pad">Binary, or too large to show</p> : f.patch === null ? <p className="note pad">Only the first 40 files show their changes</p>
                  : <><Patch lines={f.patch} />{f.cut ? <p className="note pad">Cut at 400 lines</p> : null}</>}
              </details>))}
          </Pane>
          <div className="grid">
            <Pane title="Libraries" flush>
              <Table rowKey="name" page={8} rows={x.libs} empty="Identical"
                cols={[{ title: "Package", key: "name" }, { title: "Change", mono: true, render: (r) => (r.from === null ? <State tone="good">added {r.to}</State> : r.to === null ? <State tone="bad">removed {r.from}</State> : `${r.from} to ${r.to}`) }]} />
            </Pane>
            <Pane title="Metrics" flush>
              <Table rowKey="name" rows={x.metrics} empty="None recorded"
                cols={[{ title: "Metric", key: "name" }, { title: x.from_label, align: "right", render: (r) => (r.from === null || r.from === undefined ? "-" : num(r.from)) },
                  { title: x.to_label, align: "right", render: (r) => (r.to === null || r.to === undefined ? "-" : num(r.to)) },
                  { title: "Change", align: "right", render: (r) => (r.delta === null ? "" : `${r.delta > 0 ? "+" : ""}${num(r.delta)}`) }]} />
              <p className="note pad">Whether lower or higher is better depends on the metric.</p>
            </Pane>
            <Pane title="Datasets">{x.inputs.added.length + x.inputs.removed.length === 0 ? <Empty>Identical</Empty> : <Tags>{x.inputs.added.map((i) => <State tone="good" key={i}>added {i}</State>)}{x.inputs.removed.map((i) => <State tone="bad" key={i}>removed {i}</State>)}</Tags>}</Pane>
          </div>
        </div>)}</Wait> : null}
    </div>
  );
}

export function Quota({ q }) {
  if (!q) return <Pane><Empty>The quota estimate is not part of a single-version dashboard.</Empty></Pane>;
  return (
    <div className="stack">
      <Notice tone="warn" title="This is an estimate">{q.note}</Notice>
      <Readouts>
        <Readout label="Used, rolling 7 days" value={`${q.used_h.toFixed(1)} h`} sub={`${Math.round(q.pct)}% of your limit`}>
          <Meter pct={q.pct} tone={quotaTone(q)} label="GPU hours used" />
        </Readout>
        <Readout label="Left" value={`${q.left_h.toFixed(1)} h`} sub={`of your own ${q.limit_h} h limit`} />
        <Readout label="Warnings at" value={q.warn.map((w) => `${w}%`).join(", ")} sub="kenv quota set warn 80,95" />
        <Readout label="Projects counted" value={q.projects_counted} />
      </Readouts>
      <Chart title="GPU hours per day" unit="h" hint="hours, UTC days" height={240} x="day" y="hours"
        data={q.days.map((d) => ({ ...d, day: new Date(`${d.day}T00:00:00Z`).toLocaleDateString([], { month: "short", day: "numeric", timeZone: "UTC" }) }))} />
      <p className="note">Change the limit from your terminal:</p>
      <Cmd>kenv quota set limit 30</Cmd>
    </div>
  );
}

export function Ollama({ q }) {
  return (
    <Wait q={q}>{(o) => {
      const d = o.dataset;
      const models = (d && d.models) || [];
      const biggest = Math.max(1, ...models.map((m) => m.size || 0));
      const name = d ? d.ref.split("/")[1] : o.default_name;
      const up = d ? (UPLOADS[d.upload_method] || UPLOADS.local) : null;
      const inOutput = d && d.store === "kernel-output";
      const kernel = d && (d.kernel || d.builder);
      const first = models.length ? models[0].name : "qwen2.5-coder:7b";
      return (
        <div className="stack">
          {!d ? (
            <Pane title="No models stored yet">
              <p>Ollama models are built and stored on Kaggle, so a dev session never downloads them again and nothing lands on this machine. Start a build from your terminal:</p>
              <Cmd>kenv ollama dataset build --model qwen2.5-coder:7b</Cmd>
            </Pane>) : (<>
              <Readouts>
                <Readout label={inOutput ? "Kept in kernel output" : "Dataset"} sub={`updated ${ago(d.updated)}`}
                  value={<a className="ref" href={inOutput ? `https://www.kaggle.com/code/${kernel}/output` : `https://www.kaggle.com/datasets/${d.ref}`} target="_blank" rel="noreferrer">{inOutput ? kernel : d.ref}<Icon name="external" size={13} /></a>} />
                <Readout label="Models" value={models.length} sub={`${models.filter((m) => m.source === "gguf").length} imported from GGUF`} />
                <Readout label="Packed size" value={human(d.tar_bytes)} sub={`ollama ${d.ollama_version || "?"}`} />
                <Readout label="Stored by" value={up.label} sub={up.note} tone={up.tone} />
              </Readouts>
              {inOutput ? (
                <Notice tone="warn" title="The models are on Kaggle, but not yet a dataset">
                  The builder kernel could not upload a dataset by itself, so the tar stays in its saved output. Dev sessions attach that output and still start without a download. It is replaced by the next build and holds about 20 GB at most.
                  {d.upload_error ? <code className="why">{d.upload_error}</code> : null}
                </Notice>) : null}
              {d.upload_method === "local" ? <Notice title="This build went through this machine">It was run with --upload local. Leave that option out and the next build stays on Kaggle.</Notice> : null}
              <Pane title="Stored models" flush>
                <Table rowKey="name" rows={models}
                  cols={[
                    { title: "Model", render: (m) => <span className="hash"><code><b>{m.name}</b></code></span> },
                    { title: "Size", width: "32%", render: (m) => <div className="sizebar"><div className="bar"><i style={{ width: `${(100 * (m.size || 0)) / biggest}%` }} /></div><span className="num">{human(m.size)}</span></div>, sort: (a, b) => (a.size || 0) - (b.size || 0) },
                    { title: "Parameters", key: "parameter_size" },
                    { title: "Quantization", render: (m) => (m.quantization ? <Tag mono>{m.quantization}</Tag> : null) },
                    { title: "Family", key: "family" },
                    { title: "Source", render: (m) => <Tag>{m.source === "gguf" ? "local GGUF" : m.source === "pull" ? "ollama pull" : m.source}</Tag> },
                  ]} />
              </Pane></>)}
          <Pane title="Dev session" hint="kenv ollama serve" extra={o.serve && o.serve.running ? <State tone="live">running</State> : null}>
            {!o.serve ? <Empty>Not started yet. Start a GPU session with <code>kenv ollama serve --model {first}</code></Empty> : (
              <div className="summary">
                <Tags>
                  <Tag icon="ollama" mono>{o.serve.model}</Tag><Tag>{(o.serve.gpu || "").toUpperCase()}</Tag><Tag>context {o.serve.ctx}</Tag>
                  <span className="dim">{o.serve.running ? `started ${ago(o.serve.started)}` : `ended ${ago(o.serve.ended)}${o.serve.ended_by ? `, ${o.serve.ended_by}` : ""}`}</span>
                </Tags>
                {o.serve.running && o.serve.url ? (<>
                  <p className="note">Base URL for Cline (provider Ollama, "Use custom base URL"):</p>
                  <Cmd prompt={false}>{o.serve.url}</Cmd>
                  <Notice tone="warn" title="Anyone with this URL can use the server while the session runs. Do not share it." />
                </>) : <Empty>No live URL. The session has ended, and a new session gets a new URL.</Empty>}
              </div>)}
          </Pane>
          <div className="cols-2">
            <Pane title="Builds" flush>
              <Table rowKey={(r) => r.sid || r.start} page={8} rows={o.builds} empty="No builds logged in this project"
                cols={[
                  { title: "Started", render: (r) => <span title={when(r.start)}>{ago(r.start)}</span> },
                  { title: "Took", align: "right", render: (r) => dur(r.duration_s) },
                  { title: "Result", render: (r) => <State tone={r.status === "ok" ? "good" : r.status === "running" ? "live" : "bad"} title={r.error}>{r.status || r.ended_by || r.state}</State> },
                  { title: "Logged in", key: "version" },
                ]} />
            </Pane>
            <Pane title="Commands">
              <p className="note">Add a model. The build runs on Kaggle and keeps the models already stored:</p>
              <Cmd>{`kenv ollama dataset build --model llama3.2:3b --name ${name}`}</Cmd>
              <p className="note">Import a GGUF file from this machine:</p>
              <Cmd>kenv ollama dataset add-gguf ./model.gguf --name my-model</Cmd>
              <p className="note">List what is stored:</p>
              <Cmd>kenv ollama dataset</Cmd>
              <p className="note">Start a GPU dev session for Cline:</p>
              <Cmd>{`kenv ollama serve --model ${first} --gpu t4 --ctx 16384`}</Cmd>
              {o.builder ? <p className="note">Builder kernel: <a href={`https://www.kaggle.com/code/${o.builder}`} target="_blank" rel="noreferrer"><code>{o.builder}</code></a></p> : null}
            </Pane>
          </div>
          {Object.keys(o.gguf_sources || {}).length ? (
            <Pane title="GGUF source datasets">
              <Tags>{Object.entries(o.gguf_sources).map(([m, r]) => <Tag key={m} mono><b>{m}</b> from {r}</Tag>)}</Tags>
            </Pane>) : null}
        </div>);
    }}</Wait>
  );
}
