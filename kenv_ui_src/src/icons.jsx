// A small stroke-icon set drawn for kenv (16px grid, 1.5 stroke, currentColor), so the bundle needs no icon package.
import React from "react";

const P = {
  overview: "M2.5 2.5h4.5v5H2.5z M9 2.5h4.5v3H9z M9 7.5h4.5v6H9z M2.5 9.5h4.5v4H2.5z",
  versions: "M8 2l6 3-6 3-6-3z M2 8l6 3 6-3 M2 11l6 3 6-3",
  diff: "M5 2.5v7 M3.5 4L5 2.5 6.5 4 M11 13.5v-7 M9.5 12l1.5 1.5 1.5-1.5 M2.5 12.5h5 M8.5 3.5h5",
  ollama: "M8 1.8l5.5 3v6.4L8 14.2l-5.5-3V4.8z M2.5 4.8L8 7.8l5.5-3 M8 7.8v6.4",
  quota: "M2.5 11.5a5.5 5.5 0 1 1 11 0 M8 11.5l2.6-4.2 M8 12.6a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2z",
  sessions: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12z M8 4.8V8l2.3 1.5",
  runs: "M2.5 13.5h11 M3.5 10.5l3-3.5 2.5 2 3.5-5",
  resources: "M4.5 4.5h7v7h-7z M6.5 6.5h3v3h-3z M6 2.5v2 M10 2.5v2 M6 11.5v2 M10 11.5v2 M2.5 6h2 M2.5 10h2 M11.5 6h2 M11.5 10h2",
  io: "M2.5 5.5h8 M8 3l2.5 2.5L8 8 M13.5 10.5h-8 M8 8l-2.5 2.5L8 13",
  deps: "M2.5 5L8 2.2 13.5 5v6L8 13.8 2.5 11z M2.5 5L8 7.8 13.5 5 M8 7.8v6 M5.2 3.6l5.6 2.8",
  logs: "M2.5 3.5h11v9h-11z M5 6.5L7 8 5 9.5 M8.5 10h2.5",
  branch: "M4.5 5.6v4.8 M4.5 5.6a1.6 1.6 0 1 0 0-3.2 1.6 1.6 0 0 0 0 3.2z M4.5 13.6a1.6 1.6 0 1 0 0-3.2 1.6 1.6 0 0 0 0 3.2z M11.5 7.1a1.6 1.6 0 1 0 0-3.2 1.6 1.6 0 0 0 0 3.2z M11.5 7.1c0 2.6-7 1.2-7 3.3",
  search: "M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10z M10.6 10.6l3 3",
  reload: "M13 8a5 5 0 1 1-1.6-3.7 M13 2.5v2.6h-2.6",
  copy: "M5.5 5.5h7v8h-7z M3.5 10.5v-8h7",
  check: "M3 8.5l3.2 3.2L13 5",
  left: "M10 3L5 8l5 5",
  right: "M6 3l5 5-5 5",
  down: "M3.5 6l4.5 4.5L12.5 6",
  sidebar: "M2.5 3h11v10h-11z M6 3v10",
  close: "M3.5 3.5l9 9 M12.5 3.5l-9 9",
  external: "M9 2.5h4.5V7 M13.5 2.5L7.5 8.5 M11.5 9.5v4h-9v-9h4",
  sun: "M8 10.8a2.8 2.8 0 1 0 0-5.6 2.8 2.8 0 0 0 0 5.6z M8 1.5v1.6 M8 12.9v1.6 M1.5 8h1.6 M12.9 8h1.6 M3.4 3.4l1.1 1.1 M11.5 11.5l1.1 1.1 M3.4 12.6l1.1-1.1 M11.5 4.5l1.1-1.1",
  moon: "M13.2 9.4A5.6 5.6 0 0 1 6.6 2.8 5.6 5.6 0 1 0 13.2 9.4z",
  auto: "M2.5 3h11v7.5h-11z M5.5 13.5h5 M8 10.5v3",
  warn: "M8 2.2l6.2 11H1.8z M8 6.5v3.2 M8 11.6v.4",
  info: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12z M8 7.2v3.8 M8 5v.4",
  error: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12z M5.8 5.8l4.4 4.4 M10.2 5.8l-4.4 4.4",
  dataset: "M2.5 4.2c0-1 2.5-1.8 5.5-1.8s5.5.8 5.5 1.8-2.5 1.8-5.5 1.8-5.5-.8-5.5-1.8z M2.5 4.2v7.6c0 1 2.5 1.8 5.5 1.8s5.5-.8 5.5-1.8V4.2 M2.5 8c0 1 2.5 1.8 5.5 1.8s5.5-.8 5.5-1.8",
  key: "M10.5 8.5a3 3 0 1 0-2.8-4L2.5 9.7v2.8h2.8v-1.9h1.9V8.8l.8-.8a3 3 0 0 0 2.5.5z",
  file: "M4 2.5h5l3 3v8H4z M9 2.5v3h3",
  tag: "M2.5 2.5h5l6 6-5 5-6-6z M5.3 5.3v.1",
  cmd: "M5.5 5.5h5v5h-5z M5.5 5.5H4A1.5 1.5 0 1 1 5.5 4z M10.5 5.5V4A1.5 1.5 0 1 1 12 5.5z M5.5 10.5V12A1.5 1.5 0 1 1 4 10.5z M10.5 10.5H12a1.5 1.5 0 1 1-1.5 1.5z",
};

export function Icon({ name, size = 16, className = "" }) {
  return (
    <svg className={`ic ${className}`} width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d={P[name] || P.info} />
    </svg>
  );
}
