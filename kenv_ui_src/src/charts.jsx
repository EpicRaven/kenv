// Small SVG charts drawn for the workspace: one series, one axis, a hover readout. No chart library.
// Marks follow fixed specs: columns at most 24px wide with a rounded data end, 2px lines, 8px markers with a
// surface ring, hairline grid. Text always uses text tokens; only the marks carry the series colour.
import React, { useEffect, useMemo, useRef, useState } from "react";
import { num } from "./lib.js";
import { Empty, Pane } from "./ui.jsx";

function useWidth() {
  const ref = useRef(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const ro = new ResizeObserver((es) => setW(Math.floor(es[0].contentRect.width)));
    ro.observe(el);
    setW(Math.floor(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function niceStep(span, target) {
  const raw = span / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / mag;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
}

/** -> { lo, hi, ticks } with clean tick values. `zero` anchors the scale at 0 (columns). */
function scale(values, zero, target = 4) {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (zero) { lo = Math.min(0, lo); hi = Math.max(0, hi); }
  if (lo === hi) { const pad = Math.abs(lo) * 0.1 || 1; lo -= zero ? 0 : pad; hi += pad; }
  const step = niceStep(hi - lo, target);
  lo = Math.floor(lo / step + 1e-9) * step; hi = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let t = lo; t <= hi + step / 2; t += step) ticks.push(Number(t.toPrecision(12)));
  return { lo, hi, ticks };
}

const fmtTick = (t) => (Math.abs(t) >= 10000 ? `${num(t / 1000)}K` : String(num(t)));

function Plot({ kind, data, x, y, unit, height }) {
  const [ref, w] = useWidth();
  const [hover, setHover] = useState(null);
  const rows = useMemo(() => data.filter((r) => typeof r[y] === "number" && Number.isFinite(r[y])), [data, y]);
  const m = { l: 46, r: 14, t: 16, b: 24 };
  const iw = Math.max(10, w - m.l - m.r), ih = height - m.t - m.b;
  const sc = useMemo(() => (rows.length ? scale(rows.map((r) => r[y]), kind === "column") : null), [rows, y, kind]);
  if (!rows.length) return <Empty>No data yet</Empty>;
  const n = rows.length;
  const band = iw / n;
  const cx = (i) => m.l + band * (i + 0.5);
  const py = (v) => m.t + ih - ((v - sc.lo) / (sc.hi - sc.lo)) * ih;
  const labelW = Math.max(...rows.map((r) => String(r[x]).length)) * 6.4 + 10;
  const every = Math.max(1, Math.ceil(labelW / band));
  const bw = Math.max(2, Math.min(24, band - 2));
  const h = hover !== null && rows[hover] ? rows[hover] : null;
  const tipLeft = h ? Math.min(Math.max(cx(hover), 70), w - 70) : 0;
  const last = rows[n - 1];
  // the end label sits on the side the line does not come from, so the two never cross
  const falling = n > 1 && rows[n - 2][y] > last[y];
  const endDy = falling && py(last[y]) + 20 <= m.t + ih ? 20 : -10;
  return (
    <div className="plot" ref={ref} style={{ height }} onMouseLeave={() => setHover(null)}>
      {w > 0 ? (
        <svg width={w} height={height} role="img" aria-label={`${y}${unit ? " in " + unit : ""}: ${rows.map((r) => `${r[x]} ${num(r[y])}`).join(", ")}`}>
          {sc.ticks.map((t) => (
            <g key={t}>
              <line className="grid" x1={m.l} x2={w - m.r} y1={py(t)} y2={py(t)} />
              <text className="tick" x={m.l - 8} y={py(t)} dy="0.32em" textAnchor="end">{fmtTick(t)}</text>
            </g>))}
          {rows.map((r, i) => (i % every === 0
            ? <text key={i} className="tick" x={cx(i)} y={height - 7} textAnchor="middle">{String(r[x])}</text> : null))}
          {kind === "column" ? rows.map((r, i) => {
            if (r[y] === 0) return null;   // nothing to draw: the baseline already says zero
            const y0 = py(0), y1 = py(r[y]);
            const top = Math.min(y0, y1), hgt = Math.max(1, Math.abs(y1 - y0)), rad = Math.min(4, bw / 2, hgt);
            const up = r[y] >= 0;
            const d = up
              ? `M${cx(i) - bw / 2},${top + hgt}V${top + rad}q0,${-rad} ${rad},${-rad}h${bw - 2 * rad}q${rad},0 ${rad},${rad}V${top + hgt}z`
              : `M${cx(i) - bw / 2},${top}V${top + hgt - rad}q0,${rad} ${rad},${rad}h${bw - 2 * rad}q${rad},0 ${rad},${-rad}V${top}z`;
            return <path key={i} className={`bar ${hover !== null && hover !== i ? "dimmed" : ""}`} d={d} />;
          }) : (
            <g>
              {h ? <line className="cross" x1={cx(hover)} x2={cx(hover)} y1={m.t} y2={m.t + ih} /> : null}
              {n > 1 ? <path className="line" d={rows.map((r, i) => `${i ? "L" : "M"}${cx(i)},${py(r[y])}`).join("")} /> : null}
              {rows.map((r, i) => <circle key={i} className="dot" cx={cx(i)} cy={py(r[y])} r={hover === i ? 5 : 4} />)}
              {!h ? <text className="endlabel" x={cx(n - 1) + 4} y={py(last[y]) + endDy} textAnchor="end">{num(last[y])}</text> : null}
            </g>)}
          {kind === "column" && sc.lo < 0 ? <line className="zero" x1={m.l} x2={w - m.r} y1={py(0)} y2={py(0)} /> : null}
          {rows.map((r, i) => (
            <rect key={i} className="hit" x={m.l + band * i} y={m.t} width={band} height={ih + m.b} tabIndex={0}
              onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}
              aria-label={`${r[x]}: ${num(r[y])}${unit ? " " + unit : ""}`} />))}
        </svg>) : null}
      {h ? (
        <div className="tip" style={{ left: tipLeft, top: Math.max(0, py(h[y]) - 46) }}>
          <span>{h.label && h.label !== h[x] ? `${h[x]}, ${h.label}` : String(h[x])}</span>
          <b>{num(h[y])}{unit ? ` ${unit}` : ""}</b>
        </div>) : null}
    </div>
  );
}

/** `unit` is appended to values (axis readout); `hint` is the quiet note beside the title. */
export function Chart({ title, unit, hint, kind = "column", data, x, y, height = 184 }) {
  return (
    <Pane title={title} hint={hint || unit} className="chart">
      <Plot kind={kind} data={data} x={x} y={y} unit={unit} height={height} />
    </Pane>
  );
}
