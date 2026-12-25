// What every pilot came to, for somebody new: all that were tested in one list, the surest first,
// and two of them held against each other once both are ticked. `pilots.js` and `compare.js` have
// all there is to say of them.

import {INK, BLU_TEXT, GREY, TICK, esc, fix, real, sized, scatter} from "./draw.js";
import {answer} from "./answer.js";
import {percent, switcher} from "./now.js";
import {between, curveOf, in100, than} from "./now-simple.js";

const MOST = 2;  // that are ticked at once
const FIRST = [["", "Surest first"], ["fastest", "Fastest first"], ["newest", "Newest first"]];

// The ticked ones after a press on the box of `key`: a third one takes the place of the first.
export const ticked = (had, key) => had.includes(key) ? had.filter(one => one !== key) : [...had, key].slice(-MOST);

const wide = (cells, marks = "", off = false) => `<button class="opens" ${marks}${off ? " disabled" : ""}>${cells}</button>`;

export function results(model) {
  const {pilots: told, picks, state} = model;
  if (!told) return answer({says: "Reading", simple: true});
  const track = told.tracks.find(t => t.circuit === picks.track) || told.tracks[0];
  if (!track) return answer({says: "No pilot has been tested yet", more: "Each is, once its training is over", simple: true});
  // Only those of the first group were tested alike. The others come after them, and none of those is the best.
  const [like = [], ...rest] = told.groups.map(group => group.rows.filter(row => row.tracks[track.circuit])).filter(rows => rows.length);
  const flew = row => row.tracks[track.circuit], place = row => { const at = state.runs.findIndex(run => run.key === row.key); return at < 0 ? Infinity : at; };
  const orders = {"": (a, b) => flew(b).share - flew(a).share, fastest: (a, b) => (flew(a).run_s ?? Infinity) - (flew(b).run_s ?? Infinity) || 0, newest: (a, b) => place(a) - place(b) || 0};
  const surest = [...like].sort(orders[""])[0], fastest = [...like].sort(orders.fastest)[0], ticks = picks.compare || [];
  const human = track.records.find(record => record.who.startsWith("Best human"));
  const row = r => {
    const f = flew(r), tag = r.racing ? ["now", "Flies now"] : r === surest ? ["", "Surest"] : r === fastest ? ["", "Fastest"] : null, on = ticks.includes(r.key);
    const cells = `<b class="cut">${esc(r.name)}</b><em class="${tag ? tag[0] : ""}">${tag ? tag[1] : ""}</em><s><u style="width:${(100 * f.share).toFixed(0)}%"></u></s><strong>${percent(f.share)}</strong><span>${real(f.run_s) ? `${fix(f.run_s, 2)} s` : ""}</span>${human ? `<span class="than-human">${than(track, f.run_s)}</span>` : ""}`;
    const box = r.key ? `<button class="tick-it${on ? " on" : ""}" data-tick="${esc(r.key)}" aria-pressed="${on}" aria-label="Compare ${esc(r.name)}"><i>${on ? TICK : ""}</i></button>` : `<span></span>`;
    return `<div class="res${on ? " on" : ""}">${box}${wide(cells, r.key ? `data-run="${esc(r.key)}"` : "", !r.key)}</div>`;
  };
  const words = (picks.find || "").toLowerCase().split(/\s+/), found = r => words.every(word => `${r.name} ${r.parent || ""} ${r.tries.join(" ")}`.toLowerCase().includes(word));
  const rows = group => [...group].filter(found).sort(orders[picks.first] || orders[""]).map(row).join("");
  const mine = rows(like), others = rows(rest.flat());
  const names = ticks.map(key => told.groups.flatMap(group => group.rows).find(r => r.key === key)?.name || key);
  const foot = names.length ? `<div class="ticks"><span><b>${names.map(esc).join(" and ")}</b>${names.length < MOST ? ": tick another to compare" : ""}</span><button class="link" data-tick="">Untick</button>${names.length < MOST ? "" : `<button class="does g" data-tab="compare"><span><b>Compare them</b></span></button>`}</div>` : "";
  const says = surest === fastest ? `${track.title}: ${surest.name} is the surest and the fastest` : `${track.title}: ${surest.name} is the surest, ${fastest.name} the fastest`;
  const dots = [...rest.flat().map(r => ({r, colour: GREY})), ...like.map(r => ({r, colour: INK}))].map(({r, colour}) => ({x: flew(r).run_s, y: 100 * flew(r).share, colour, ring: r.racing, name: r.racing || r === surest || r === fastest || ticks.includes(r.key) ? r.name : ""}));
  return answer({says, simple: true}) + `<div class="easy" id="results"><div class="p scores"><div class="sorts">${switcher(told.tracks.map(t => ({key: t.circuit, name: t.title})), track.circuit, "track")}${switcher(FIRST.map(([key, name]) => ({key, name})), picks.first || "", "first")}<input id="find" type="search" placeholder="Find a pilot" aria-label="Find a pilot" autocomplete="off" spellcheck="false" value="${esc(picks.find || "")}"></div>
<div class="res names"><span></span><div class="opens"><span>Pilot</span><span></span><span class="over-bar">Clean flights</span><span>Three laps</span>${human ? `<span class="than-human">Best human ${fix(human.s, 2)} s</span>` : ""}</div></div>
<div class="scroll" data-keep="results">${mine}${others ? `<div class="apart">Tested in other conditions</div>${others}` : ""}${mine || others ? "" : `<div class="note">No pilot is called that.</div>`}</div>${foot}</div>
<div class="p sure"><div class="h">Fast or sure?<span>best at the top left</span></div><div class="fit" data-fit="sure">${scatter({...sized(model.sizes, "sure", 480, 400), dots, lines: human ? [{x: human.s, says: "Best human"}] : [], xName: "three laps, seconds", yName: "clean flights, of 100"})}</div></div></div>`;
}

// ---- Two of them side by side.
const COLOURS = [INK, BLU_TEXT];

// Who does what better, in words, by whether more of the second's drones finish and whether it is
// faster: 1, 0 or -1 each. `s` is by how much, or null for no more than that it is.
function verdict([a, b], finish, speed, s = null) {
  const surer = finish > 0 ? b : finish < 0 ? a : "", faster = speed > 0 ? b : speed < 0 ? a : "", by = s == null ? "faster" : `${fix(Math.abs(s), 2)} s faster`;
  if (surer && surer === faster) return `${surer} crashes less and is ${by}`;
  return [surer && `${surer} crashes less`, faster && `${faster} is ${by}`].filter(Boolean).join(", ") || "No real difference";
}

// The same over all the tracks both flew: only what holds for each of them.
const holds = signs => { const some = [...new Set(signs.filter(Boolean))]; return some.length > 1 ? null : some[0] || 0; };
function overall(names, judged) {
  if (!judged) return ["They can't be compared", "They flew no track in common"];
  if (!judged.tracks.length) return ["They can't be compared", "They were tested in different conditions"];
  const finish = holds(judged.tracks.map(t => t.finish)), speed = holds(judged.tracks.map(t => t.speed));
  if (finish == null || speed == null) return ["Each is better on another track"];
  return [verdict(names, finish, speed)];
}

export function pair(model) {
  const told = model.compare, back = `<button class="helped" data-tab="results">All pilots</button>`;
  if (!told || told.runs.length < MOST) return answer({says: told ? "Tick two pilots to compare them" : "Reading", simple: true, beside: back});
  const runs = told.runs.slice(0, MOST), names = runs.map(run => run.name), [judged] = told.judged, [says, more = ""] = overall(names, judged);
  const tracks = runs[0].tests.filter(t => runs[1].tests.some(o => o.circuit === t.circuit)).map(t => [t, runs[1].tests.find(o => o.circuit === t.circuit)]);
  const bars = (title, values, most, written, best) => `<div class="pairs"><span>${title}</span>${values.map((value, i) => `<div><b class="cut">${esc(names[i])}</b><s><u style="width:${(100 * (value || 0) / most).toFixed(1)}%;background:${COLOURS[i]}"></u></s><strong${best === i ? ` class="good"` : ""}>${written(value)}</strong></div>`).join("")}</div>`;
  const better = sign => sign > 0 ? 1 : sign < 0 ? 0 : -1;
  const panels = tracks.map(([a, b]) => {
    const j = judged?.tracks.find(t => t.circuit === a.circuit), slowest = 1.15 * Math.max(a.run_s || 0, b.run_s || 0) || 1;
    return `<div class="p held-against"><div class="h">${esc(a.title)}<span>${j ? esc(verdict(names, j.finish, j.speed, j.faster_s)) : ""}</span></div>${bars("Clean flights, of 100", [a.share, b.share], 1, in100, better(j?.finish))}${bars("Three laps", [a.run_s, b.run_s], slowest, v => `${fix(v, 2)} s`, better(j?.speed))}</div>`;
  }).join("");
  const lines = runs.map((run, i) => ({run, ys: between(run), colour: COLOURS[i], width: 3, name: run.name})).filter(({ys}) => ys.some(real));
  const learnt = lines.length ? `<div class="p learnt"><div class="h">How they learnt<span>seconds between crashes</span></div><div class="fit" data-fit="learnt">${curveOf(lines, sized(model.sizes, "learnt", 720, 260), {equals: true})}</div></div>` : "";
  const differs = told.differs.map(d => `<div class="tr"><div class="q">${esc(d.name)}</div>${d.values.slice(0, MOST).map(value => `<div>${esc(value)}</div>`).join("")}</div>`).join("");
  const taught = `<div class="p taught"><div class="h">What was different in training?</div>${differs ? `<div class="tr hd"><div></div>${names.map((name, i) => `<div style="color:${COLOURS[i]}"><b>${esc(name)}</b></div>`).join("")}</div><div class="scroll" data-keep="taught">${differs}</div>` : `<div class="note">Nothing.</div>`}</div>`;
  return answer({says, more, simple: true, beside: back}) + `<div class="easy two-up" id="pair">${panels}${learnt}${taught}</div>`;
}
