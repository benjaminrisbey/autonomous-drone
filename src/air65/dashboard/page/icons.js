// The small drawings beside words, all lines of one width on a square of 24. Each takes the colour
// of the words around it. Those that name a state have colours of their own.

const PATHS = {
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14M20 20l-4-4",
  training: "M3 17l5-5 4 4 9-10M15 6h6v6",
  flights: "M4 19c0-5 4-4 6-7s-1-7 3-7 3 5 6 5M18 10h2M3 19h2",
  fly: "M21 3 3 10.500l7.500 3L13.500 21z",
  compare: "M6 20V10M12 20V4M18 20v-7",
  card: "M4 7h16v10H4zM8 17v3M12 17v3M16 17v3",
  more: "M4 12h2M11 12h2M18 12h2",
  down: "M6 9.500l6 6 6-6",
  sort: "M8 10l4-4 4 4M8 14l4 4 4-4",
  next: "M9 5l7 7-7 7",
  back: "M15 5l-7 7 7 7",
  shut: "M6 6l12 12M18 6L6 18",
  plus: "M12 5v14M5 12h14",
  filter: "M4 6h16M7 12h10M10 18h4",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  play: "M7 4.500v15l12-7.500z",
  pause: "M8 5v14M16 5v14",
  earlier: "M18 5v14l-10-7zM6 5v14",
  later: "M6 5v14l10-7zM18 5v14",
  gear: "M12 15.200a3.200 3.200 0 1 0 0-6.400 3.200 3.200 0 0 0 0 6.400M12 2.800v2.700M12 18.500v2.700M4 7.400l2.400 1.300M17.600 15.300l2.400 1.300M4 16.600l2.400-1.300M17.600 8.700l2.400-1.300",
  warn: "M12 4L2.800 20h18.400zM12 10v4.500M11 17.300h2",
  file: "M6 3h8l4 4v14H6zM14 3v4h4",
  lock: "M6 11h12v9H6zM8.500 11V8a3.500 3.500 0 0 1 7 0v3",
  enter: "M19 6v7H6M10 8.500L5.500 13l4.500 4.500",
  up: "M6 14.500l6-6 6 6",
  cards: "M4 4h7v7H4zM14 4h6v7h-6zM4 14h7v6H4zM14 14h6v6h-6z",
  rows: "M4 6h16M4 12h16M4 18h16",
  sieve: "M4 6h16M4 12h16M4 18h16M16 3.500v5M8 9.500v5M13 15.500v5",
  keys: "M3 6.500h18v11H3zM6 10h2M10 10h2M14 10h2M8 14h8",
  best: "M12 19V6M6.500 11.500L12 6l5.500 5.500",
  eye: "M2.500 12c4-7.500 15-7.500 19 0-4 7.500-15 7.500-19 0zM12 14.800a2.800 2.800 0 1 0 0-5.600 2.800 2.800 0 0 0 0 5.600",
  left: "M20 12H5M11 6l-6 6 6 6",
  right: "M4 12h15M13 6l6 6-6 6",
};
// `says` is what the drawing stands for, where no words beside it say so.
export const icon = (name, look = "", says = "") => `<svg class="icon${look && ` ${look}`}" viewBox="0 0 24 24" ${says ? `role="img" aria-label="${says}"` : `aria-hidden="true"`}><path d="${PATHS[name]}"/></svg>`;

// A state's mark is a slanted plate with a sign on it, or, of what is still to come, only its edge.
const plate = (colour, sign) => `<path d="M4 0h12l-4 16H0z" fill="${colour}"/><path d="${sign}" fill="none" stroke="var(--dark)" stroke-width="2"/>`;
const edge = (colour, more = "") => `<path d="M4.700 1h10l-3.500 14h-10z" fill="none" stroke="${colour}" stroke-width="1.700"${more}/>`;
// How far something is: the same edge, filled from below.
const filled = share => { const up = 14 * share; return `<path d="M1.200 15h10l${(up / 4).toFixed(1)} ${(-up).toFixed(1)}h-10z" fill="var(--blue)"/>${edge("var(--ink)")}`; };
const MARKS = {
  ok: plate("var(--green)", "M4.500 8.200l2.500 2.500 4.600-5.200"),
  no: plate("var(--red)", "M5 5l6 6M11 5l-6 6"),
  warn: plate("var(--orange)", "M8.500 3.500L7.700 9M7.400 11l-.4 2"),
  cut: plate("var(--edge)", "M4.500 8h7"),
  wait: edge("var(--edge)", ` stroke-dasharray="2.400 2.200"`),
  todo: edge("var(--edge)"),
  busy: filled(.5),
};
// The mark of a state: "ok", "no", "warn", "cut" for what was ended early, "wait", "todo" and "busy",
// or "go" for what is `share` of its way. `says` is what it is for whoever hears the page read out.
export const mark = (kind, says = "", share = 0) => `<svg class="mark${kind === "busy" ? " waits" : ""}" viewBox="0 0 16 16" ${says ? `role="img" aria-label="${says}"` : `aria-hidden="true"`}>${kind === "go" ? filled(Math.max(.06, share)) : MARKS[kind]}</svg>`;
