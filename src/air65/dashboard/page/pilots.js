// The Pilots screen: every pilot that was tested, grouped by how it was tested, with the best
// human's times, and each one against the standard pilot.

import {ACCENT, FAINT, QUIET, apart, brief, count, esc, fix, flag, kv, part, percent, real, scatter, sized, sure} from "./draw.js";
import {icon} from "./icons.js";

const SHORT = {better: "Better", worse: "Worse", mixed: "Mixed", same: "Same"};

// How a pilot did on one track: how many of its drones flew clean, and the middle drone's best
// three laps, with the quickest drone's behind it.
function flown(track, t, chosen) {
  const look = `c${chosen ? " chosen" : ""}`;
  if (!t) return `<div class="${look}"><span class="q">–</span></div>`;
  const says = `${track.full}: ${count(t.finished)} of ${count(t.drones)} flew clean, best three laps ${fix(t.run_s, 2)} s, the fastest drone ${fix(t.best_run_s, 2)} s`;
  return `<div class="${look}" title="${esc(says)}">${part(t.share, percent(t.share), sure(t.share))}<span class="s ${t.beats.length ? "good" : "q"}">${fix(t.run_s, 2)} s</span></div>`;
}

// A pilot on every track. Where it was tested on none of the first ones, which may be all that is in
// sight, their columns say on which it was.
function across(row, tracks, chosen) {
  const cell = t => flown(t, row.tracks[t.circuit], t === chosen), first = tracks.findIndex(t => row.tracks[t.circuit]);
  if (first < 2) return tracks.map(cell).join("");
  const on = tracks.filter(t => row.tracks[t.circuit]).map(t => t.title).join(", "), says = `Tested on ${on}`;
  // On a phone, which has the column of one track, there is only that.
  const spare = tracks.indexOf(chosen) < first ? cell(chosen).replace(`class="c`, `class="spare c`) : "";
  return `<div class="only-on q cut" style="grid-column:span ${first}" title="${esc(says)}">${esc(says)}</div>${spare}${tracks.slice(first).map(cell).join("")}`;
}

function line(row, tracks, chosen) {
  const j = row.against, tries = apart(row), says = [row.name, row.parent ? `from ${row.parent}` : "", tries].filter(Boolean).join(", ");
  const verdict = row.racing ? flag("race", "Standard") : j ? flag(j.look, SHORT[j.verdict]) : "";
  const name = row.key ? `<button class="long whole" data-watch="${esc(row.key)}" title="${esc(says)}">${esc(row.name)}</button>` : `<b class="long" title="${esc(says)}">${esc(row.name)}</b>`;
  return `<div class="tr${row.racing ? " on" : ""}"><div class="whose">${name}<span class="q xs cut">${esc(brief(row.when))}</span></div><div class="versus">${verdict}</div>${across(row, tracks, chosen)}</div>`;
}

const choice = (tracks, track) => `<select data-pick="track" aria-label="Track">${tracks.map(t => `<option value="${esc(t.circuit)}"${t === track ? " selected" : ""}>${esc(t.title)}</option>`).join("")}</select>`;

function table(told, track) {
  const {tracks} = told, is = t => `c${t === track ? " chosen" : ""}`, all = told.groups.reduce((sum, g) => sum + g.rows.length, 0);
  const head = `<div class="tr hd"><span>Pilot</span><span class="versus" title="${esc(told.rule)}">Verdict</span>${tracks.map(t => `<span class="${is(t)}" title="${esc(t.full)}">${esc(t.title)}</span>`).join("")}</div>`;
  const human = `<div class="tr human"><span>Best human</span><span class="versus"></span>${tracks.map(t => `<span class="${is(t)}">${t.records.map(r => `${fix(r.s, 2)} s`).join(", ") || "–"}</span>`).join("")}</div>`;
  const groups = told.groups.map(g => `<div class="group"><span>${esc(g.how)}</span><span>${count(g.rows.length)}</span></div>${g.rows.map(r => line(r, tracks, track)).join("")}`).join("");
  return `<section class="tested"><div class="hh top-of"><h1 class="n3">Pilots</h1><span class="q">${count(all)}</span><span class="grow"></span><span class="q s key"><i class="dot" style="background:var(--green)"></i>Faster than the best human</span></div>
${tracks.length ? `<div class="sift one">${choice(tracks, track)}<span class="grow"></span><span class="q">Best human ${track.records.map(r => `${fix(r.s, 2)} s`).join(", ") || "–"}</span></div>` : ""}
${all ? `<div class="scroll table" data-keep="pilots" style="--tracks:${tracks.length}">${head}${human}${groups}</div>` : `<div class="empty">${icon("training")}<b>No pilot has been tested yet</b></div>`}</section>`;
}

function fast(told, track, sizes) {
  const {tracks} = told;
  if (!track) return "";
  const rows = told.groups.flatMap((g, i) => g.rows.map(r => ({...r, first: i === 0}))).filter(r => r.tracks[track.circuit]);
  const like = rows.filter(r => r.first), among = like.length ? like : rows;
  const surest = Math.max(...among.map(r => r.tracks[track.circuit].share)), quick = Math.min(...among.map(r => r.tracks[track.circuit].run_s).filter(real));
  const dots = rows.map(r => {
    const t = r.tracks[track.circuit], named = r.racing || among.includes(r) && (t.share === surest || t.run_s === quick);
    return {x: t.run_s, y: 100 * t.share, colour: r.racing ? ACCENT : r.first ? QUIET : FAINT, ring: r.racing, name: named ? r.name : ""};
  });
  const lines = track.records.map(r => ({x: r.s, says: "Best human"}));
  return `<section class="p fast"><div class="h"><h2>Fast against sure</h2>${choice(tracks, track)}</div>
<div class="fit" data-fit="scatter">${scatter({...sized(sizes, "scatter", 318, 310), dots, lines, xName: "Best three laps, s", yName: "Flew clean, %"})}</div></section>`;
}

function racing(told) {
  const r = told.race;
  if (!r) return `<section class="p racing"><p class="q">No standard pilot yet</p></section>`;
  const others = r.made_by && r.made_by !== r.name ? `, made by ${r.made_by}` : "";
  const opens = r.made_by ? `<div class="does"><button class="btn" data-watch="${esc(r.made_by)}">Open run</button><a class="btn" href="/flights#pilot=${encodeURIComponent(r.name)}">${icon("flights", "small")}Flights</a><a class="btn" href="#tab=compare&compare=${encodeURIComponent(r.made_by)}">${icon("compare", "small")}Compare</a></div>` : "";
  return `<section class="p racing"><div class="between q s"><span>Standard pilot</span><span>since ${esc(brief(r.when))}</span></div><div class="n1 cut">${esc(r.name)}</div><p class="q s">${esc(r.how + others)}</p>${opens}</section>`;
}

function others(told) {
  if (!told.others.length) return "";
  const rows = told.others.flatMap(o => told.tracks.filter(t => o.tracks[t.circuit]).map(t => ({name: `${o.name}, ${t.title}`, value: `${count(o.tracks[t.circuit].finished)} of ${count(o.tracks[t.circuit].drones)}`})));
  return `<section class="p others"><div class="h"><h2>Other tests</h2><span>${count(told.others.length)}</span></div>${kv(rows)}</section>`;
}

export function pilots(model) {
  const told = model.pilots, track = told.tracks.find(t => t.circuit === model.picks.track) || told.tracks[0];
  return `<div class="page pilots" id="pilots">${table(told, track)}<aside class="rail" data-keep="rail">${racing(told)}${fast(told, track, model.sizes)}${others(told)}</aside></div>`;
}
