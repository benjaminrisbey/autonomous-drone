// The small drawings beside words, all lines of one width on a square of 24. Each takes the colour
// of the words around it. Those that name a state have colours of their own.

const PATHS = {
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14M20 20l-4-4",
  training: "M3 17l5-5 4 4 9-10M15 6h6v6",
  flights: "M4 19c0-5 4-4 6-7s-1-7 3-7 3 5 6 5M19 10h.01M4 19h.01",
  fly: "M21 3 3 10.500l7.500 3L13.500 21z",
  compare: "M6 20V10M12 20V4M18 20v-7",
  card: "M4 7h16v10H4zM8 17v3M12 17v3M16 17v3",
  more: "M5 12h.01M12 12h.01M19 12h.01",
  down: "M6 9.500l6 6 6-6",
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
  warn: "M12 4L2.800 20h18.400zM12 10v4.500M12 17.300h.01",
  file: "M6 3h8l4 4v14H6zM14 3v4h4",
  lock: "M6 11h12v9H6zM8.500 11V8a3.500 3.500 0 0 1 7 0v3",
  eye: "M2.500 12c4-7.500 15-7.500 19 0-4 7.500-15 7.500-19 0zM12 14.800a2.800 2.800 0 1 0 0-5.600 2.800 2.800 0 0 0 0 5.600",
};
export const icon = (name, look = "") => `<svg class="icon${look && ` ${look}`}" viewBox="0 0 24 24" aria-hidden="true"><path d="${PATHS[name]}"/></svg>`;

const ROUND = 2 * Math.PI * 6.500;  // of the ring that shows how far something is
const disc = (colour, shape) => `<circle cx="8" cy="8" r="8" fill="${colour}"/><path d="${shape}" fill="none" stroke="var(--panel)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
const ring = share => `<circle cx="8" cy="8" r="6.500" fill="none" stroke="var(--edge)" stroke-width="2.400"/><circle cx="8" cy="8" r="6.500" fill="none" stroke="var(--yellow)" stroke-width="2.400" stroke-linecap="round" stroke-dasharray="${(ROUND * share).toFixed(1)} ${ROUND.toFixed(1)}" transform="rotate(-90 8 8)"/>`;
const MARKS = {
  ok: disc("var(--green)", "M4.800 8.200l2.200 2.200 4.200-4.600"),
  no: disc("var(--red)", "M5.500 5.500l5 5M10.500 5.500l-5 5"),
  warn: disc("var(--yellow)", "M8 4.200v4.600M8 11.600h.01"),
  cut: disc("var(--faint)", "M5 8h6"),
  wait: `<circle cx="8" cy="8" r="7" fill="none" stroke="var(--faint)" stroke-width="1.800" stroke-dasharray="2.200 2.200"/>`,
  todo: `<circle cx="8" cy="8" r="7" fill="none" stroke="var(--yellow)" stroke-width="1.800"/>`,
  busy: ring(0.3).replace("--yellow", "--accent"),
};
// The mark of a state: "ok", "no", "warn", "cut" for what was ended early, "wait", "todo" and "busy",
// or "go" for what is `share` of its way. `says` is what it is for whoever hears the page read out.
export const mark = (kind, says = "", share = 0) => `<svg class="mark${kind === "busy" ? " turns" : ""}" viewBox="0 0 16 16" ${says ? `role="img" aria-label="${says}"` : `aria-hidden="true"`}>${kind === "go" ? ring(Math.max(0.04, share)) : MARKS[kind]}</svg>`;
