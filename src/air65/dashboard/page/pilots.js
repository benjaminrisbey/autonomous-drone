// The Pilots screen: every pilot that was tested, grouped by how it was tested, with the times
// to beat, and each one against the pilot that the race window flies.

import {INK, BLU_TEXT, MAG, esc, fix, count, real, apart, flag, kv, part, sized, scatter, play} from "./draw.js";
import {switcher} from "./now.js";

const SHORT = {better: "Better", worse: "Worse", mixed: "Mixed", same: "Same"};

// How a pilot did on one track: a replay if there is one, how many of its drones flew clean, the
// middle drone's best three laps, and the quickest drone's. In a table these are four of its columns, and in a block a line.
function flown(track, t, replay) {
  const title = `<div class="ttl">${esc(track.title)}</div>`;
  if (!t) return `<div class="flown never">${title}<div></div><div class="not">not flown</div></div>`;
  return `<div class="flown">${title}<div class="again">${replay ? play(replay) : ""}</div>${part(t.share, `<b>${count(t.finished)}</b>${t.drones === 1000 ? "" : ` of ${count(t.drones)}`}`)}
<div><b${t.beats.length ? ` class="good"` : ""}>${fix(t.run_s, 2)}</b></div><div class="q best">${fix(t.best_run_s, 2)}</div></div>`;
}

function line(row, tracks) {
  const j = row.against;
  const verdict = row.racing ? flag("race", "Race window") : j ? flag(j.look, SHORT[j.verdict]) : "";
  const tries = apart(row), from = row.parent ? ` <span class="q">from ${esc(row.parent)}</span>` : "";
  const name = `<b class="nm">${esc(row.name)}</b>${from}${tries ? " &nbsp;" + esc(tries) : ""}`;
  const cells = tracks.map(t => flown(t, row.tracks[t.circuit], row.replays.find(r => r.track === t.full))).join("");
  const opens = row.key ? ` data-run="${esc(row.key)}" tabindex="0" role="link"` : "";
  return `<div class="tr row"${opens}><div class="cut whose" title="${esc(row.name)}${tries ? ": " + esc(tries) : ""}">${name}</div><div class="q when">${esc(row.when || "")}</div>${cells}<div class="versus">${verdict}</div></div>`;
}

// How the pilots stand in a box `room` wide: a row for each, which without the day of its test and
// its best three laps needs less room, or a block for each, with a line for each track it flew.
const form = (tracks, room) => room >= 420 + 260 * tracks ? "rows" : room >= 296 + 204 * tracks ? "rows tight" : "blocks";

function table(told, sizes) {
  const tracks = told.tracks, stands = form(tracks.length, sizes.table ? sizes.table.w : 1240);
  const titles = `<div class="tr hd"><div></div><div class="when"></div>${tracks.map(t => `<div class="title">${esc(t.title)}</div>`).join("")}<div></div></div>`;
  const columns = `<div></div><div>Flew clean</div><div>Best 3, s</div><div class="best">Fastest</div>`;
  const names = stands === "blocks" ? `<div class="flown hd"><div>Track</div>${columns}</div>`
    : `${titles}<div class="tr hd"><div>Pilot</div><div class="when">Tested</div>${columns.repeat(tracks.length)}<div>Against it</div></div>`;
  const groups = told.groups.map(g => `<div class="tr gr">${esc(g.how)}</div>${g.rows.map(r => line(r, tracks)).join("")}`).join("");
  const beat = tracks.filter(t => t.records.length).map(t => `${esc(t.title)}: ` + t.records.map(r => `${esc(r.who)} <b>${fix(r.s, 2)}</b>`).join(", ")).join(" &nbsp;·&nbsp; ");
  return `<div class="p table"><div class="h">Pilots that were tested<span>each with 1,000 drones it never trained with, unless it says otherwise</span></div>
<div class="k beat">Times to beat for three laps in a row, in seconds. ${beat} &nbsp;·&nbsp; Best 3: the middle drone's best three laps in a row; fastest: those of the fastest drone. &nbsp;·&nbsp; Green: faster than one of them. &nbsp;·&nbsp; A square with an arrow plays a replay.</div>
<div class="scroll ${stands}" data-keep="pilots" data-fit="table" style="--tracks:${tracks.length}"><div class="heads">${names}</div>${groups}</div>
<div class="note rule">Only pilots of one group compare: they were tested alike. ${esc(told.rule)}</div></div>`;
}

function fast(told, picks, sizes) {
  const tracks = told.tracks, track = tracks.find(t => t.circuit === picks.track) || tracks[0];
  if (!track) return `<div class="p fast"><div class="h">Fast against sure</div><div class="note">No pilot has been tested yet.</div></div>`;
  const rows = told.groups.flatMap((g, i) => g.rows.map(r => ({...r, first: i === 0}))).filter(r => r.tracks[track.circuit]);
  const like = rows.filter(r => r.first), among = like.length ? like : rows;
  const sure = Math.max(...among.map(r => r.tracks[track.circuit].share)), quick = Math.min(...among.map(r => r.tracks[track.circuit].run_s).filter(real));
  const dots = rows.map(r => {
    const t = r.tracks[track.circuit], named = r.racing || among.includes(r) && (t.share === sure || t.run_s === quick);
    return {x: t.run_s, y: 100 * t.share, colour: r.first ? INK : BLU_TEXT, ring: r.racing, name: named ? r.name : ""};
  });
  // Whoever flew it is named in full over the table: here is room for the name and the time.
  const lines = track.records.map(r => ({x: r.s, says: `${r.who.replace(/ \(.+\)$/, "")} ${fix(r.s, 2)}`}));
  const names = [[`background:${INK}`, "tested like the race window's pilot"], [`background:${BLU_TEXT}`, "tested otherwise"], [`background:none;border:3px solid ${MAG}`, "in the race window"]];
  return `<div class="p fast"><div class="h">Fast against sure<span>up and to the left is better</span></div><div class="measures alone">${switcher(tracks.map(t => ({key: t.circuit, name: t.title})), track.circuit, "track")}</div>
<div class="fit" data-fit="scatter">${scatter({...sized(sizes, "scatter", 570, 350), dots, lines, xName: "the middle drone's best three laps, s", yName: "flew clean, of 100"})}</div>
<div class="legend">${names.map(([look, says]) => `<div><i class="round" style="${look}"></i>${says}</div>`).join("")}</div></div>`;
}

function racing(told) {
  const r = told.race;
  if (!r) return `<div class="p racing"><div class="h">The race window flies</div><div class="note">No pilot has been put in the race window yet.</div></div>`;
  const rows = told.tracks.filter(t => r.tracks[t.circuit]).map(t => {
    const f = r.tracks[t.circuit];
    return {name: t.full, value: `${count(f.finished)} of ${count(f.drones)} clean, best three laps in ${fix(f.run_s, 2)} s`};
  });
  const made = r.made_by ? r.made_by === r.name ? "its training's own name" : `the pilot that the training ${r.made_by} made` : "no training here made this file";
  const shows = r.replays.length ? `<div class="more"><span class="k">Replays</span>${r.replays.map(x => play(x, x.track.split(", ").pop())).join("")}</div>` : "";
  return `<div class="p racing"><div class="h">The race window flies<span>put there ${esc(r.when || "")}</span></div><div class="flies"><div class="big">${esc(r.name)}</div><div>${esc(made)}</div></div><div class="k">${esc(r.how)}</div>${kv(rows)}${shows}</div>`;
}

function others(told) {
  const tracks = told.tracks.filter(t => told.others.some(o => o.tracks[t.circuit]));
  const rows = told.others.map(o => `<div class="tr"><div class="cut"><b>${esc(o.name)}</b> <span class="q">in ${esc(o.log)}.log</span></div>${tracks.map(t => { const f = o.tracks[t.circuit]; return `<div>${f ? `${count(f.finished)} of ${count(f.drones)}` : ""}</div>`; }).join("")}</div>`).join("");
  return `<div class="p others"><div class="h">Other tests in the logs<span>${told.others.length} that did not end a training</span></div><div class="scroll" data-keep="others" style="--tracks:${tracks.length}"><div class="tr hd heads"><div>What its log calls it</div>${tracks.map(t => `<div>${esc(t.title)}</div>`).join("")}</div>${rows}</div></div>`;
}

export function pilots(model) {
  const told = model.pilots;
  if (!told) return `<div class="main pilots" id="pilots"><div class="p"><div class="note">Reading the tests…</div></div></div>`;
  return `<div class="main pilots" id="pilots">${table(told, model.sizes || {})}<div class="col side">${fast(told, model.picks, model.sizes)}${racing(told)}${others(told)}</div></div>`;
}
