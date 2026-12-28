// What flights are looked for by: the words that sift them, their numbers, and what a few typed
// letters may mean. What is chosen is kept as sieve.js has it, and nothing here draws.

import {fix, real} from "./draw.js";
import {like} from "./order.js";
import {flown} from "./parts.js";
import {chosen, keeps, meets, spanned, toggled} from "./sieve.js";
import {whole} from "./tracks.js";

export const LAST = "No track";  // what a blackbox file has instead of one
const DAY_S = 86400;

// The ways a flight ended, each with its name and its colour.
export const ENDS = {
  landed: ["Landed", "green"], finished: ["Flew its laps", "green"], pipe: ["Touched a pipe", "red"], lost: ["Lost its way", "orange"], video: ["Video stopped", "pink"], missed: ["Missed its spot", "orange"],
  stopped: ["Stopped by me", "lilac"], battery: ["Battery low", "cyan"], other: ["Ended early", "grey"], file: ["Log file", "violet"],
};
const SAYS = [["file", r => r.kind === "blackbox"], ["finished", r => r.kind === "run"], ["landed", r => r.passed], ["pipe", r => /\bhit\b/.test(r.reason)], ["video", r => /no video/.test(r.reason)], ["stopped", r => /by hand/.test(r.reason)], ["battery", r => /battery/.test(r.reason)], ["lost", r => /\blost\b/.test(r.reason)], ["missed", r => /landing failed|from its spot/.test(r.reason)]];
export const ended = r => (SAYS.find(([, is]) => is(r)) || ["other"])[0];

// The kept runs all are of the simulator, and only a real drone writes blackbox files.
export const simulated = r => r.kind === "run" || Boolean(r.simulated);
export const wrong = r => r.passed === false;
// What flew it, in a word or two.
export const by = r => r.pilot ? flown({pilot: r.pilot}).small.replace(/ of \d.*$/, "") : "";

export const FILTERS = [
  {id: "end", name: "How it ended", of: ended},
  {id: "flown", name: "Flown", of: r => simulated(r) ? "sim" : "real"},
  {id: "pilot", name: "Pilot", of: by},
  {id: "season", name: "Season", of: r => r.season || []},  // which flight-list.js gives it
  {id: "track", name: "Track", of: r => r.track},
  {id: "went", name: "How it went", of: r => r.kind === "blackbox" ? [] : wrong(r) ? "wrong" : "well"},
];
export const WENT = {well: ["Went well", "green"], wrong: ["Went wrong", "red"]};
export const FLOWN = {real: ["Real", "orange"], sim: ["Simulated", "cyan"]};

const midnight = now => { const day = new Date(now); day.setHours(0, 0, 0, 0); return day / 1000; };
// Of today 0, of yesterday 1, and so on.
const daysAgo = (r, now = Date.now()) => Math.max(0, Math.ceil((midnight(now) - r.at) / DAY_S));
const ago = days => days === 0 ? "today" : days === 1 ? "yesterday" : `${fix(days, 0)} days ago`;
export const NUMBERS = [
  {id: "score", name: "Score", of: r => r.most ? r.points : null, says: v => fix(v, 0), colour: "green", step: 1, axis: "Score"},
  {id: "laps", name: "Three laps", of: r => r.best_s ?? null, says: v => `${fix(v, 1)} s`, colour: "indigo", step: .1, axis: "Three laps, s"},
  {id: "days", name: "When", of: daysAgo, says: ago, colour: "orange", step: 1, axis: "Days ago"},
  {id: "top", name: "Top speed", of: r => r.top_mps ?? null, says: v => `${fix(v, 1)} m/s`, colour: "cyan", step: .1, axis: "Top speed, m/s"},
  {id: "air", name: "Closest", of: r => real(r.closest_m) ? 100 * r.closest_m : null, says: v => `${fix(v, 0)} cm`, colour: "pink", step: 1, axis: "Closest to a pipe, cm"},
  {id: "volts", name: "Lowest battery", of: r => r.least_volts ?? null, says: v => `${fix(v, 2)} V`, colour: "violet", step: .01, axis: "Lowest battery, V"},
];

// What each word of a filter is called, with its colour. `name` gives a track's.
export function named(all, name) {
  const words = of => [...new Set(all.map(of))].filter(Boolean);
  return {
    end: ENDS, flown: FLOWN, went: WENT,
    pilot: Object.fromEntries(words(by).sort((a, b) => b.localeCompare(a, "en", {numeric: true})).map(pilot => [pilot, [pilot, "lilac"]])),
    season: Object.fromEntries(words(r => r.season).sort((a, b) => (+b || 0) - (+a || 0)).map(id => [id, [whole(id), "lime"]])),
    track: Object.fromEntries(words(r => r.track).map(track => [track, [name(track), "indigo"]])),
  };
}

const said = (r, name) => [r.key, r.track, name(r.track), by(r), r.written, r.file, r.reason, ENDS[ended(r)][0], simulated(r) ? "simulated" : "real"];
export const found = (all, {only, within, find}, name) => all.filter(r => meets(r, FILTERS, only) && keeps(r, NUMBERS, within) && (!find || like(said(r, name), find)));

// ---- What was typed.

const LIMITS = [  // [what is typed, which number it limits, from and to]
  [/^under ([\d.]+) ?s?$/, "laps", v => [null, v]], [/^over ([\d.]+) ?s$/, "laps", v => [v, null]],
  [/^over (\d+)$/, "score", v => [v, null]], [/^under (\d+) points$/, "score", v => [null, v]],
  [/^over ([\d.]+) ?m\/s$/, "top", v => [v, null]], [/^under ([\d.]+) ?cm$/, "air", v => [null, v]],
  [/^today$/, "days", () => [null, 0]], [/^yesterday$/, "days", () => [1, 1]], [/^last (\d+) days$/, "days", v => [null, v]],
];
export const EXAMPLES = ["under 10 s", "over 90", "yesterday", "over 7 m/s"];

// What the letters may mean, the likeliest first: {says, of, colour, picks}. `picks` is what is chosen
// with it. `names` is what named() gives.
export function meant(typed, {only, within}, names) {
  const letters = typed.trim().toLowerCase();
  if (!letters) return [];
  const limits = LIMITS.flatMap(([is, id, limit]) => { const at = is.exec(letters); return at ? [[id, limit(Number(at[1]))]] : []; })
    .map(([id, [from, to]]) => ({says: letters[0].toUpperCase() + letters.slice(1), of: NUMBERS.find(n => n.id === id).name, colour: NUMBERS.find(n => n.id === id).colour, picks: {only, within: spanned(within, id, from, to), find: ""}}));
  const on = chosen(only).map(([id, word]) => `${id}=${word}`), starts = says => says.toLowerCase().split(/\s+/).some((_, i, all) => all.slice(i).join(" ").startsWith(letters));
  const words = FILTERS.flatMap(({id, name}) => Object.entries(names[id]).filter(([word, [says]]) => starts(says) && !on.includes(`${id}=${word}`)).map(([word, [says, colour]]) => ({says, of: name, colour, picks: {only: toggled(only, id, word), within, find: ""}})));
  return [...limits, ...words];
}
