// Building blocks of the workspace: panes, readouts, tables, tags, notices, the copyable command line.
import React, { useEffect, useMemo, useState } from "react";
import { Icon } from "./icons.jsx";
import { copyText } from "./lib.js";

export function Spinner({ label = "Loading" }) {
  return <div className="spin" role="status" aria-label={label}><i /><i /><i /></div>;
}

export function Notice({ tone = "info", title, children }) {
  return (
    <div className={`notice ${tone}`} role={tone === "error" ? "alert" : "note"}>
      <Icon name={tone === "error" ? "error" : tone === "warn" ? "warn" : "info"} />
      <div>{title ? <b>{title}</b> : null}{children ? <div>{children}</div> : null}</div>
    </div>
  );
}

export function Fail({ error }) { return error ? <Notice tone="error" title={error} /> : null; }

export function Wait({ q, children }) {
  if (q.error && !q.data) return <Fail error={q.error} />;
  if (q.loading && !q.data) return <div className="center"><Spinner /></div>;
  return q.data ? children(q.data) : null;
}

export function Empty({ children }) { return <div className="empty">{children}</div>; }

/** A pane: a titled region separated by hairlines, the unit every page is built from. */
export function Pane({ title, hint, extra, children, flush, className = "" }) {
  return (
    <section className={`pane ${flush ? "flush" : ""} ${className}`}>
      {title || extra ? (
        <header className="pane-head">
          <h3>{title}{hint ? <span className="hint">{hint}</span> : null}</h3>
          {extra ? <div className="pane-extra">{extra}</div> : null}
        </header>) : null}
      <div className="pane-body">{children}</div>
    </section>
  );
}

/** Readouts sit together in one strip, divided by hairlines (not a row of separate cards). */
export function Readouts({ children, className = "" }) { return <div className={`readouts ${className}`}>{children}</div>; }

export function Readout({ label, value, sub, tone, children }) {
  return (
    <div className="readout">
      <div className="lbl">{label}</div>
      <div className="val">{tone ? <i className={`state ${tone}`} aria-hidden="true" /> : null}{value}</div>
      {sub ? <div className="sub">{sub}</div> : null}
      {children}
    </div>
  );
}

export function Meter({ pct, tone = "", label }) {
  const p = Math.max(0, Math.min(100, pct || 0));
  return (
    <div className={`meter ${tone}`} role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p)} aria-label={label}>
      <i style={{ width: `${p}%` }} />
    </div>
  );
}

export function Tag({ children, tone = "", icon, title, mono }) {
  return <span className={`tag ${tone} ${mono ? "mono" : ""}`} title={title}>{icon ? <Icon name={icon} size={12} /> : null}{children}</span>;
}

/** A state shown as dot + word, so it never depends on colour alone. */
export function State({ tone, children, title }) {
  return <span className={`statelbl ${tone}`} title={title}><i className={`state ${tone}`} aria-hidden="true" />{children}</span>;
}

export function Tags({ children }) { return <div className="tags">{children}</div>; }

export function Branch({ name }) { return <span className="branch"><Icon name="branch" size={13} />{name}</span>; }

export function Metric({ name, value }) { return <span className="metric">{name}<b>{value}</b></span>; }

export function CopyButton({ text, label = "Copy" }) {
  const [done, setDone] = useState(false);
  useEffect(() => { if (!done) return undefined; const t = setTimeout(() => setDone(false), 1400); return () => clearTimeout(t); }, [done]);
  return (
    <button type="button" className="iconbtn" title={done ? "Copied" : label} aria-label={label}
      onClick={async (e) => { e.stopPropagation(); if (await copyText(text)) setDone(true); }}>
      <Icon name={done ? "check" : "copy"} size={14} />
    </button>
  );
}

/** A command or URL shown as a terminal line, with a copy button. */
export function Cmd({ children, prompt = true }) {
  return (
    <div className="cmd">
      {prompt ? <span className="ps" aria-hidden="true">$</span> : null}
      <code>{children}</code>
      <CopyButton text={String(children)} label="Copy command" />
    </div>
  );
}

export function Hash({ h }) {
  if (!h) return <span className="dim">-</span>;
  return <span className="hash" title={h}><code>{h.slice(0, 12)}</code><CopyButton text={h} label="Copy SHA-256" /></span>;
}

export function Switch({ checked, onChange, children }) {
  return (
    <label className="switch">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <i aria-hidden="true" /><span>{children}</span>
    </label>
  );
}

export function Search({ value, onChange, placeholder, width = 260 }) {
  return (
    <label className="search" style={{ width }}>
      <Icon name="search" size={14} />
      <input type="search" value={value} placeholder={placeholder} aria-label={placeholder} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export function Select({ value, onChange, options, label, disabled }) {
  return (
    <span className="select">
      <select value={value || ""} aria-label={label} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
      <Icon name="down" size={12} />
    </span>
  );
}

/** A plain data table: optional sorting per column, and "show more" instead of page numbers. */
export function Table({ cols, rows, rowKey, empty = "Nothing here yet", page = 0, onRow, isSelected }) {
  const [sort, setSort] = useState(null);   // { i, dir }
  const [shown, setShown] = useState(page || Infinity);
  const key = typeof rowKey === "function" ? rowKey : (r) => r[rowKey];
  const sorted = useMemo(() => {
    if (!sort || !cols[sort.i] || !cols[sort.i].sort) return rows;
    const out = [...rows].sort(cols[sort.i].sort);
    return sort.dir < 0 ? out.reverse() : out;
  }, [rows, sort, cols]);
  const view = sorted.slice(0, shown);
  return (
    <div className="tablewrap">
      <table className="table">
        <thead>
          <tr>{cols.map((c, i) => {
            const on = sort && sort.i === i;
            return (
              <th key={c.title || i} className={c.align === "right" ? "r" : ""} style={c.width ? { width: c.width } : undefined}
                aria-sort={on ? (sort.dir > 0 ? "ascending" : "descending") : undefined}>
                {c.sort ? (
                  <button type="button" className="thbtn" onClick={() => setSort(on ? (sort.dir > 0 ? { i, dir: -1 } : null) : { i, dir: 1 })}>
                    {c.title}<span className={`arrow ${on ? (sort.dir > 0 ? "up" : "dn") : ""}`} aria-hidden="true" />
                  </button>) : c.title}
              </th>);
          })}</tr>
        </thead>
        <tbody>
          {view.map((r) => (
            <tr key={key(r)} className={`${onRow ? "click" : ""} ${isSelected && isSelected(r) ? "sel" : ""}`} onClick={onRow ? () => onRow(r) : undefined}>
              {cols.map((c, i) => <td key={c.title || i} className={`${c.align === "right" ? "r num" : ""} ${c.mono ? "mono" : ""}`}>{c.render ? c.render(r) : r[c.key]}</td>)}
            </tr>))}
          {rows.length === 0 ? <tr><td colSpan={cols.length} className="none">{empty}</td></tr> : null}
        </tbody>
      </table>
      {sorted.length > shown ? (
        <div className="more"><button type="button" className="btn" onClick={() => setShown(shown + (page || 20))}>Show {Math.min(page || 20, sorted.length - shown)} more</button><span className="dim">{sorted.length - shown} not shown</span></div>) : null}
    </div>
  );
}

export function Mark({ text, q }) {
  if (!q) return text;
  const parts = text.split(new RegExp(`(${q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "i"));
  return parts.map((p, i) => (p.toLowerCase() === q.toLowerCase() ? <mark key={i}>{p}</mark> : p));
}
