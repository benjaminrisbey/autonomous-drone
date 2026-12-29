// All tracks: every pilot that was tested, in one wall of its tests, grouped by how it was tested, with
// the best human's times over it. A cell says how many of its drones flew clean there, in the colour of
// how sure that is, and the middle drone's three laps.

import {brief, count, esc, fix, real, signed, sure, tenth} from "./draw.js";
import {behind} from "./details.js";
import {no} from "./held.js";
import {icon} from "./icons.js";
import {MOST_COMPARED} from "./narrowing.js";
import {chip, flag, title} from "./plates.js";

// Each verdict in a word, with its colour and what it comes to.
export const VERDICTS = {
  better: ["Better", "green", "more finish or faster", "nothing worse"],
  same: ["Same", "cyan", "no real difference", ""],
  mixed: ["Mixed", "orange", "one thing better", "one worse"],
  worse: ["Worse", "red", "fewer finish or slower", ""],
};
export const human = t => t.records[0]?.s;
// How a pilot stands against the standard one, in a word and its colour.
export const word_of = row => row.racing ? ["Standard", "lime"] : row.against ? VERDICTS[row.against.verdict] || ["Other test", "grey"] : ["Other test", "grey"];
// What the colours of the cells stand for.
export const KEY = [["green", "95 and up"], ["cyan", "80 and up"], ["orange", "65 and up"], ["red", "less"]].map(([colour, says]) => `<span class="key">${chip(colour)}${says}</span>`).join("") + `<span class="key">${icon("best", "small")}beats the human</span>`;

// How a pilot did on one track, with an arrow where its three laps beat the best human's.
function flown(row, track, on) {
  const t = row.tracks[track.circuit];
  if (!t) return `<div class="c none${on ? " in" : ""}">–</div>`;
  const by = real(human(track)) ? t.run_s - human(track) : null, its = row.against?.tracks.find(x => x.circuit === track.circuit);
  const told = behind(`wall-${row.key ?? row.name}-${track.circuit}`, [{name: "Flew clean", value: `${count(t.finished)} of ${count(t.drones)}`}, {name: "Middle, three laps", value: `${fix(t.run_s, 2)} s`}, {name: "Fastest drone", value: `${fix(t.best_run_s, 2)} s`}, {name: "Best lap", value: `${fix(t.best_lap_s, 2)} s`}, {name: "Top speed", value: `${fix(t.fastest_mps, 1)} m/s`}, ...by == null ? [] : [{name: "Against the best human", value: `${signed(by, 2)} s`}], ...its ? [{name: "Against the standard pilot", value: its.says}] : []], `${row.name}, ${track.title}`);
  return `<div class="c${on ? " in" : ""}"><button class="test ${sure(t.share)}" ${row.key ? `data-pilot="${esc(row.key)}" data-of` : "data-track"}="${esc(track.circuit)}"${told.marks}><b class="big">${tenth(t.share)}</b>${by < 0 ? icon("best", "small") : ""}<span>${fix(t.run_s, 2)}</span>${told.more}</button></div>`;
}
// A row of the wall. One that is no training, as a test by hand, can't be marked or ticked.
function line(row, tracks, track, on, picked) {
  const [word, colour] = word_of(row), i = picked.indexOf(row.key), ticked = row.key && i >= 0, says = esc([row.name, row.parent ? `from ${row.parent}` : "", ...row.tries || [], brief(row.when)].filter(Boolean).join(", "));
  const tick = row.key ? `<input type="checkbox" class="tick" data-tick="${esc(row.key)}" aria-label="Compare ${esc(row.name)}"${ticked ? " checked" : ""}${!ticked && picked.length >= MOST_COMPARED ? ` disabled title="Up to ${MOST_COMPARED} at once"` : ""}>` : "<i></i>";
  const name = row.key ? `<button class="whole" data-pilot="${esc(row.key)}" title="${says}"${on ? ` aria-current="true"` : ""}>${title(row.name)}</button>` : title(row.name, ` title="${says}"`);
  return `<div class="tr${on ? " on" : ""}"${row.key ? ` data-row="${esc(row.key)}"` : ""}><div class="whose">${tick}${ticked ? no(i) : ""}${name}${colour === "grey" ? "" : flag(on && row.racing ? "ink" : colour, word)}</div>${tracks.map(t => flown(row, t, t === track)).join("")}</div>`;
}

// The wall. `groups` are those of the dashboard's answer with the rows that are to be shown, in their
// order. `track` is the one that was chosen, or null: its column stands out, and `sorted` says whether
// the rows are in its order. `on` is the key of the pilot that is marked, `picked` those that are ticked.
export function wall({tracks, groups, track, sorted, on, picked}) {
  const heads = `<div class="tr hd"><span></span>${tracks.map(t => `<button class="c${t === track ? " in" : ""}" data-track="${esc(t.circuit)}" aria-pressed="${t === track}" title="${esc(t.full)}">${esc(t.title)}${t === track && sorted ? icon("down", "small") : ""}</button>`).join("")}</div>`;
  const best = `<div class="tr human"><span class="cut">Best human, three laps</span>${tracks.map(t => `<b class="c">${real(human(t)) ? `${fix(human(t), 2)} s` : "–"}</b>`).join("")}</div>`;
  const rows = groups.filter(g => g.rows.length).map(g => `<div class="group"><span class="cut">${esc(g.how)}</span><span>${count(g.rows.length)}</span></div>${g.rows.map(r => line(r, tracks, track, !!r.key && r.key === on, picked)).join("")}`).join("");
  return `<div class="scroll table wall" data-keep="pilots" style="--tracks:${tracks.length}">${heads}${best}${rows}</div>`;
}
