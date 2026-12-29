// The Pilots screen: every pilot that was tested, in one wall of its tests, grouped by how it was
// tested, with the best human's times over it. At the left the one that is marked, and below how fast
// each is against how sure, more of one track in numbers, and what the verdicts come to.

import {brief, count, esc, fix, kv, real, scatter, shorter, signed, sized, strip, sure, tenth} from "./draw.js";
import {behind, details} from "./details.js";
import {icon} from "./icons.js";
import {MOST_COMPARED} from "./runs.js";
import {bar, big, button, chip, flag, link, panel, plate, title} from "./plates.js";

// Each verdict in a word, with its colour and what it comes to.
export const VERDICTS = {
  better: ["Better", "green", "more finish or faster", "nothing worse"],
  same: ["Same", "cyan", "no real difference", ""],
  mixed: ["Mixed", "orange", "one thing better", "one worse"],
  worse: ["Worse", "red", "fewer finish or slower", ""],
};
const mean = row => { const some = Object.values(row.tracks); return some.length ? some.reduce((sum, t) => sum + t.share, 0) / some.length : null; };
const rows_of = told => told.groups.flatMap((g, i) => g.rows.map(r => ({...r, how: g.how, first: i === 0})));
// The standard pilot stands in the wall as the run that made it. Without that run it is a row of its own.
export const chosen = (told, picks) => { const all = rows_of(told); return all.find(r => (r.key ?? r.name) === picks.pilot) || all.find(r => r.racing) || told.race && {...told.race, racing: true} || all[0]; };
const human = t => t.records[0]?.s;
const word_of = row => row.racing ? ["Standard", "lime"] : row.against ? VERDICTS[row.against.verdict] || ["Other test", "grey"] : ["Other test", "grey"];

// How a pilot did on one track: how many of its drones flew clean, and the middle drone's best three
// laps, with an arrow where that beats the best human.
function flown(row, track, on) {
  const t = row.tracks[track.circuit];
  if (!t) return `<div class="c none${on ? " in" : ""}">–</div>`;
  const by = real(human(track)) ? t.run_s - human(track) : null, its = row.against?.tracks.find(x => x.circuit === track.circuit);
  const told = behind(`wall-${row.key ?? row.name}-${track.circuit}`, [{name: "Flew clean", value: `${count(t.finished)} of ${count(t.drones)}`}, {name: "Middle, three laps", value: `${fix(t.run_s, 2)} s`}, {name: "Fastest drone", value: `${fix(t.best_run_s, 2)} s`}, {name: "Best lap", value: `${fix(t.best_lap_s, 2)} s`}, {name: "Top speed", value: `${fix(t.fastest_mps, 1)} m/s`}, ...by == null ? [] : [{name: "Against the best human", value: `${signed(by, 2)} s`}], ...its ? [{name: "Against the standard pilot", value: its.says}] : []], `${row.name}, ${track.title}`);
  return `<div class="c${on ? " in" : ""}"><button class="test ${sure(t.share)}" data-pilot="${esc(row.key ?? row.name)}" data-of="${esc(track.circuit)}"${told.marks}><b class="big">${tenth(t.share)}</b>${by < 0 ? icon("best", "small") : ""}<span>${fix(t.run_s, 2)}</span>${told.more}</button></div>`;
}
function line(row, tracks, track, on, picked) {
  const [word, colour] = word_of(row), key = row.key ?? row.name, ticked = picked.includes(row.key);
  return `<div class="tr${on ? " on" : ""}"><div class="whose">${row.key ? `<input type="checkbox" class="tick" data-tick="${esc(row.key)}" aria-label="Compare ${esc(row.name)}"${ticked ? " checked" : ""}${!ticked && picked.filter(Boolean).length >= MOST_COMPARED ? " disabled" : ""}>` : "<i></i>"}<button class="whole" data-pilot="${esc(key)}" title="${esc([row.name, row.parent ? `from ${row.parent}` : "", ...row.tries, brief(row.when)].filter(Boolean).join(", "))}"${on ? ` aria-current="true"` : ""}>${title(row.name)}</button>${colour === "grey" ? "" : flag(on && row.racing ? "ink" : colour, word)}</div>${tracks.map(t => flown(row, t, t === track)).join("")}</div>`;
}
// A track that was chosen puts those that flew it first, the surest one on top, group by group.
function wall(told, track, on, picked, sorted) {
  const {tracks} = told, on_it = r => r.tracks[track.circuit]?.share ?? -1, flew = r => on_it(r) >= 0, inOrder = rows => sorted ? [...rows].sort((a, b) => on_it(b) - on_it(a)) : rows;
  const heads = `<div class="tr hd"><span></span>${tracks.map(t => `<button class="c${t === track ? " in" : ""}" data-track="${esc(t.circuit)}" aria-pressed="${t === track}" title="${esc(t.full)}">${esc(t.title)}${t === track && sorted ? icon("down", "small") : ""}</button>`).join("")}</div>`;
  const best = `<div class="tr human"><span class="cut">Best human, three laps</span>${tracks.map(t => `<b class="c">${real(human(t)) ? `${fix(human(t), 2)} s` : "–"}</b>`).join("")}</div>`;
  const groups = (sorted ? [...told.groups].sort((a, b) => b.rows.some(flew) - a.rows.some(flew)) : told.groups).map(g => `<div class="group"><span class="cut">${esc(g.how)}</span><span>${count(g.rows.length)}</span></div>${inOrder(g.rows).map(r => line(r, tracks, track, (r.key ?? r.name) === (on.key ?? on.name), picked)).join("")}`).join("");
  const key = [["green", "95 and up"], ["cyan", "80 and up"], ["orange", "65 and up"], ["red", "less"]].map(([colour, says]) => `<span class="key">${chip(colour)}${says}</span>`).join("") + `<span class="key">${icon("best", "small")}beats the human</span>`;
  return `<section class="p wall fills"><div class="h"><h2 class="tag lilac">Pilots</h2><i class="hatch lilac"></i><span class="says-so cut">flew clean in %, and the middle drone's three laps in seconds</span><div class="right">${key}</div></div><div class="scroll table" data-keep="pilots" style="--tracks:${tracks.length}">${heads}${best}${groups}</div></section>`;
}

// The one that is marked. `run` is the training that made it, or null where that isn't known.
function pilot(told, on, run) {
  const some = told.tracks.filter(t => on.tracks[t.circuit]), other = on.racing ? null : told.race;
  const bars = some.map(t => { const mine = on.tracks[t.circuit], its = other?.tracks[t.circuit]; return `<div class="did"><b class="cut">${esc(shorter(some)(t))}</b>${bar(mine.share, sure(mine.share), its ? its.share : null)}<b>${tenth(mine.share)} %</b><span class="s ${mine.beats.length ? "good" : "q"}">${fix(mine.run_s, 2)} s</span><span class="s q">${real(human(t)) ? `human ${fix(human(t), 2)}` : ""}</span></div>`; }).join("");
  const rows = [["Made by", on.made_by || (on.key ? `${on.name}, ${brief(on.when)}` : "")], ["Goes on from", on.parent], ["New in it", on.tries?.join(", ")], ["On", on.machine], ["Tested as", on.how]].filter(([, value]) => value).map(([name, value]) => ({name, value}));
  const flown = Object.values(run?.flights || {}).find(f => f.state === "made"), crashed = run && run.result?.tracks.find(t => run.flights?.[t.circuit]?.state === "made");
  const gates = flown ? `<div class="dark strips"><div class="between s"><span>Crashed on the way to</span><span>${esc(crashed.title)}, of ${count(flown.drones)}</span></div>${strip(flown.gates)}</div>` : "";
  return panel("list pilot", "Pilot", word_of(on)[1], on.racing ? `since ${esc(brief(told.race?.when || on.when).replace(/ \d\d:\d\d$/, ""))}` : esc(word_of(on)[0]), `<div class="scroll" data-keep="pilot">${other ? `<div class="between s q"><span>Flew clean</span><span><i class="aim"></i> is ${esc(other.name)}</span></div>` : ""}${bars}${kv(rows)}${gates}</div>${on.key ? `<div class="acts">${button("Open run", ` data-watch="${esc(on.key)}"`, {look: "main", sign: "enter"})}${link("Flights", `/flights#pilot=${encodeURIComponent(on.name)}`)}</div>` : ""}`);
}

// The track that the lower boxes are of, in the box that opens the tracks to choose from.
const choice = track => `<button class="choice slim first" data-open="tracks" aria-haspopup="dialog"><span>Track</span><b class="big cut">${esc(track.title)}</b><kbd>T</kbd></button>`;
// What the dialog of track-picker.js is told here. `known` are the site's tracks as tracks.js has them, of
// which those can be chosen that pilots were tested on.
export function picking(model, known) {
  const told = model.pilots, on = told && chosen(told, model.picks);
  if (!on) return {all: [], chosen: "", told: {}};
  const tested = new Map(told.tracks.map(t => [t.circuit, t])), all = known.filter(t => tested.has(t.id)), rows = rows_of(told), flew = t => rows.filter(r => r.tracks[t.id]);
  const track = told.tracks.find(t => t.circuit === model.picks.track) || told.tracks.find(t => on.tracks[t.circuit]) || told.tracks[0];
  const about = it => {
    const some = flew(it), [surest] = some.toSorted((a, b) => b.tracks[it.id].share - a.tracks[it.id].share), mine = on.tracks[it.id], record = human(tested.get(it.id)), most = 1.080 * Math.max(record || 0, mine?.run_s || 0, 1);
    const time = (says, s, colour) => real(s) ? `<div class="time"><span>${says}</span><b class="big">${fix(s, 2)}</b>${bar(s / most, colour)}</div>` : "";
    return `<p class="q">${it.season ? `RaceGOW, season ${it.season}` : "Mine"}</p><h3 class="big">${esc(it.number ? `Track ${it.number}` : it.short || it.title)}</h3>${time("Best human", record, "lilac")}${time(esc(on.name), mine?.run_s, "cyan")}`
      + `<div class="rows">${[["Pilots tested on it", count(some.length)], ["Surest", surest && `${esc(surest.name)}, ${tenth(surest.tracks[it.id].share)} %`], ["Gates", it.gates], ["Pipes", it.pipes?.length]].filter(([, v]) => v).map(([name, v]) => `<div class="kv"><span>${name}</span><b>${v}</b></div>`).join("")}</div>`;
  };
  return {all, chosen: track?.circuit || "", told: {about, note: t => `${count(flew(t).length)} tested`, figure: t => real(human(tested.get(t.id))) ? fix(human(tested.get(t.id)), 2) : ""}};
}
// Those that are as sure as any, or as fast, say their names. The others do where there is room.
function fast(told, track, on, sizes) {
  const rows = rows_of(told).filter(r => r.tracks[track.circuit]);
  const dots = rows.map(r => { const t = r.tracks[track.circuit], is = (r.key ?? r.name) === (on.key ?? on.name); return {x: t.run_s, y: 100 * t.share, colour: is ? "var(--lime)" : r.racing ? "var(--green)" : r.first ? "var(--lilac)" : "var(--dim)", ring: is, name: r.name}; });
  return panel("fast dark-in", "Fast, sure", "cyan", choice(track), `<div class="dark"><div class="fit" data-fit="scatter">${scatter({...sized(sizes, "scatter", 540, 230), dots, lines: track.records.map(r => ({x: r.s, says: `Best human ${fix(r.s, 2)}`})), xName: "three laps, seconds", yName: "up: flew clean, %"})}</div></div>`);
}
function numbered(track, on, run) {
  const t = on.tracks[track.circuit], its = run?.result?.tracks.find(x => x.circuit === track.circuit);
  const rows = !t ? [] : its ? [...details(its)[0].filter(r => !r.name.startsWith("Against")), ...details(its)[1].filter(r => /^(Half|The slowest)/.test(r.name))] : [{name: "Finished", value: `${tenth(t.share)} %`}];
  const more = t ? [...rows, {name: "Middle, three laps", value: `${fix(t.run_s, 2)} s`}, {name: "Fastest, three laps", value: `${fix(t.best_run_s, 2)} s`}, {name: "Best lap", value: `${fix(t.best_lap_s, 2)} s`}, {name: "Top speed", value: `${fix(t.fastest_mps, 1)} m/s`}] : [];
  return panel("numbered", esc(track.title), t ? sure(t.share) : "grey", esc(on.name), `<div class="in scroll" data-keep="numbered">${more.length ? kv(more) : `<p class="q">Not tested there</p>`}</div>`);
}
function verdicts(told) {
  const all = rows_of(told), n = Object.groupBy(all.filter(r => r.against), r => r.against.verdict), apart = all.filter(r => !r.racing && !r.against).length;
  return panel("verdicts", "Verdicts", "orange", told.race ? `against ${esc(told.race.name)}` : "", `<div class="in" title="${esc(told.rule)}">${Object.entries(VERDICTS).map(([key, [word, colour, says, more]]) => `<div class="verdict">${flag(colour, word)}<span>${says}${more ? `<br><i class="q">${more}</i>` : ""}</span><b class="big">${n[key]?.length || 0}</b></div>`).join("")}${apart ? `<div class="verdict">${flag("grey", "Other test")}<span>not to be compared</span><b class="big">${apart}</b></div>` : ""}</div>`);
}
function others(told) {
  if (!told.others.length) return "";
  const rows = told.others.flatMap(o => told.tracks.filter(t => o.tracks[t.circuit]).map(t => ({says: `${o.name}, ${t.title}`, more: `${count(o.tracks[t.circuit].finished)} of ${count(o.tracks[t.circuit].drones)} flew clean`})));
  return panel("others", "By hand", "violet", count(told.others.length), `<div class="in">${rows.map(r => `<p><b>${esc(r.says)}</b><br><span class="q s">${r.more}</span></p>`).join("")}</div>`);
}

export function pilots(model) {
  const told = model.pilots, {picks, pilot: run, sizes, state} = model;
  const on = chosen(told, picks);
  if (!on) {
    const next = state.runs.find(r => r.alive);
    return `<div class="page pilots" id="pilots"><div class="side">${plate({word: "None", colour: "violet", name: "pilots tested", value: "0", says: "A run is tested when it ends"})}</div><section class="p opens fills wide"><h1 class="big">No pilot has been tested yet</h1><p>${next ? `${esc(next.name)} is tested when it ends${next.left ? `, in ${esc(next.left)}` : ""}.` : "A run is tested when it ends."}</p></section></div>`;
  }
  const track = told.tracks.find(t => t.circuit === picks.track) || told.tracks.find(t => on.tracks[t.circuit]) || told.tracks[0], own = run && run.name === on.name ? run : null, [word, colour] = word_of(on);
  const top = plate({word: on.name, colour, name: word, value: `${tenth(mean(on))} %`, says: on.racing ? "Fly uses it" : on.against ? `${VERDICTS[on.against.verdict]?.[2] || on.against.word} against ${told.race?.name}` : on.how});
  return `<div class="page pilots" id="pilots"><div class="side">${top}${pilot(told, on, own)}</div><div class="mid" data-keep="mid">${wall(told, track, on, picks.compare, track.circuit === picks.track)}<div class="low">${fast(told, track, on, sizes)}${numbered(track, on, own)}<div class="stack">${verdicts(told)}${others(told)}</div></div></div></div>`;
}
