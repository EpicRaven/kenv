// The pages of the workspace. Each one renders what the local `kenv ui` server reads from .kenv/ (read-only).
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "./icons.jsx";
import { Chart } from "./charts.jsx";
import { ago, dur, human, isGpu, num, plural, useApi, when } from "./lib.js";
import {
  Branch, Cmd, CopyButton, Empty, Fail, Hash, Mark, Meter, Metric, Notice, Pane, Readout, Readouts, Search, Select, State, Switch, Table,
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

export function Overview({ ov, live, rows, version, pick, quota, gateway }) {
  const sessions = rows.reduce((a, r) => a + (r.sessions || 0), 0);
  const total = rows.reduce((a, r) => a + (r.total_s || 0), 0);
  const act = rows.find((r) => r.version === ov.active);
  const gw = gateway && gateway.serve;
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
        <Pane title="LiteLLM gateway" extra={<button type="button" className="link" onClick={() => pick(null, "litellm")}>Open LiteLLM</button>}>
          {gw && gw.running && gw.url ? (
            <div className="summary">
              <code className="ref">{gw.url}</code>
              <Tags><State tone="live">running</State>{gw.litellm_version ? <Tag mono>litellm {gw.litellm_version}</Tag> : null}</Tags>
              <p className="dim">Started {ago(gw.started)} on a Kaggle CPU kernel. The credentials of this run are on the LiteLLM page.</p>
            </div>) : <Empty>No gateway running. Start one on Kaggle with <code>kenv litellm serve</code></Empty>}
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
const KIND = { "litellm-serve": "LiteLLM gateway" };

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
            {KIND[s.kind] ? <Tag icon="gateway">{KIND[s.kind]}</Tag> : null}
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

const CRED_NOTE = {
  LITELLM_MASTER_KEY: "admin key and the admin UI password",
  LITELLM_SALT_KEY: "encrypts the provider keys stored in the database",
  POSTGRES_PASSWORD: "password of this session's PostgreSQL",
};

function Credentials({ creds, env }) {
  const [show, setShow] = useState(false);
  const secret = (k) => /KEY|PASSWORD/.test(k);
  const hide = (v) => (v.length > 14 ? `${v.slice(0, 6)}${"\u2022".repeat(10)}${v.slice(-4)}` : "\u2022".repeat(10));
  return (
    <Pane title="Credentials of this run" hint="new on every run" extra={<button type="button" className="link" onClick={() => setShow((x) => !x)}>{show ? "Hide values" : "Show values"}</button>}>
      <Table rowKey="k" rows={Object.entries(creds).map(([k, v]) => ({ k, v }))} empty="No credentials"
        cols={[
          { title: "Name", render: (r) => <code><b>{r.k}</b></code> },
          { title: "Value", render: (r) => <span className="hash"><code>{secret(r.k) && !show ? hide(r.v) : r.v}</code></span> },
          { title: "What it is", render: (r) => <span className="dim">{CRED_NOTE[r.k] || ""}</span> },
          { title: "", align: "right", render: (r) => <CopyButton text={r.v} /> },
        ]} />
      <p className="note">The whole .env, with the public URL, ready to paste or save:</p>
      <Cmd prompt={false}>{show ? env : env.replace(/^(\w*(?:KEY|PASSWORD)\w*)=.*$/gm, "$1=\u2022\u2022\u2022\u2022\u2022\u2022")}</Cmd>
      <CopyButton text={env} label="Copy the .env" />
      <Notice tone="warn" title="Anyone with the URL and the master key controls this gateway. These values stop working when the session ends." />
    </Pane>
  );
}

export function LiteLLM({ q }) {
  return (
    <Wait q={q}>{(o) => {
      const s = o.serve;
      const run = !!(s && s.running && s.url);
      return (
        <div className="stack">
          {!s ? (
            <Pane title="No gateway started yet">
              <p>LiteLLM's quickstart (gateway, PostgreSQL and admin UI) runs on a Kaggle kernel, so it uses Kaggle's CPU, RAM and bandwidth and none of yours. Start it from your terminal:</p>
              <Cmd>kenv litellm serve</Cmd>
            </Pane>) : (<>
              <Readouts>
                <Readout label="Gateway" value={run ? "online" : "ended"} tone={run ? "live" : ""} sub={run ? `started ${ago(s.started)}` : `ended ${ago(s.ended)}${s.ended_by ? `, ${s.ended_by}` : ""}`} />
                <Readout label="LiteLLM" value={s.litellm_version || "-"} sub="proxy, in a clean virtualenv" />
                <Readout label="Session" value={s.session} sub={`version ${s.version}`} />
                <Readout label="Kernel" value={<a className="ref" href={`https://www.kaggle.com/code/${s.kernel}`} target="_blank" rel="noreferrer">{s.kernel}<Icon name="external" size={13} /></a>} sub="private, CPU" />
              </Readouts>
              {run ? (<>
                <Pane title="Endpoints" extra={<State tone="live">running</State>}>
                  <p className="note">Gateway URL (it changes whenever a new session starts):</p>
                  <Cmd prompt={false}>{s.url}</Cmd>
                  <p className="note">OpenAI-compatible base URL for your apps and agents:</p>
                  <Cmd prompt={false}>{`${s.url}/v1`}</Cmd>
                  {s.ui_url ? <>
                    <p className="note">Admin UI (user <code>admin</code>, password is the master key):</p>
                    <p><a href={s.ui_url} target="_blank" rel="noreferrer"><code>{s.ui_url}</code></a></p>
                  </> : <p className="note">This LiteLLM build ships no admin UI. Add provider keys through the API (<code>/model/new</code>) with the master key.</p>}
                </Pane>
                {o.creds ? <Credentials creds={o.creds} env={o.env} /> : (
                  <Notice tone="warn" title="The credentials are not on this machine">They are written when the session starts and removed when it ends. If this session was started from another machine, run kenv litellm creds there.</Notice>)}
              </>) : <Empty>No live URL. The session has ended, its database is deleted and a new session gets a new URL and new credentials.</Empty>}
            </>)}
          <div className="cols-2">
            <Pane title="Sessions" flush>
              <Table rowKey={(r) => r.sid || r.start} page={8} rows={o.serves} empty="No gateway sessions logged in this project"
                cols={[
                  { title: "Started", render: (r) => <span title={when(r.start)}>{ago(r.start)}</span> },
                  { title: "Took", align: "right", render: (r) => dur(r.duration_s) },
                  { title: "State", render: (r) => <State tone={r.state === "running" ? "live" : "good"}>{r.state === "running" ? "running" : r.ended_by || r.state}</State> },
                  { title: "Logged in", key: "version" },
                ]} />
            </Pane>
            <Pane title="Commands">
              <p className="note">Start a gateway on Kaggle (new URL and credentials every run):</p>
              <Cmd>kenv litellm serve</Cmd>
              <p className="note">Print the credentials of the running gateway as a .env file:</p>
              <Cmd>kenv litellm creds</Cmd>
              <p className="note">Write the .env somewhere else:</p>
              <Cmd>kenv litellm serve --out ./gateway.env</Cmd>
            </Pane>
          </div>
        </div>);
    }}</Wait>
  );
}
