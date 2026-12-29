// The pilots that are ticked, held against each other in a box under the others: their names in a row,
// each with what it did on the track that is shown, then what their trainings were told differently,
// every value once with those that have it, or how they learned, curve over curve. Each has a number
// and a colour that it keeps wherever it stands on the page.

import {chart, count, esc, fix, shown, sized, tenth} from "./draw.js";
import {icon} from "./icons.js";
import {button, tabs} from "./plates.js";
import {plotted} from "./reading.js";

// Not green, orange or red: on these screens those say how something is doing. Eight colours can't all be
// told apart by everybody, so the number always stands with its colour.
export const COLOURS = ["lilac", "lime", "cyan", "pink", "gold", "azure", "teal", "chalk"];
const INKS = [...COLOURS.slice(0, -1).map(name => `var(--${name})`), "var(--white)"];
const PARTS = [["differs", "What differs", "orange"], ["learning", "Learning", "cyan"]];
const ACROSS = [["update", "By update"], ["hours", "By hours"]];
const NAMED = {Tracks: "Learned on"};
export const no = i => `<b class="no ${COLOURS[i]}">${i + 1}</b>`;

// The dashboard's answer on those that are ticked, once it is of just those: after a tick the page
// is drawn before it has come.
const answered = (model, picked) => { const told = model.compare; return told && told.runs.length === picked.length && told.runs.every((r, i) => r.key === picked[i].key) ? told : null; };
// Two are needed to differ, so one alone shows how it learned.
const part_of = (picks, n) => PARTS.find(([id]) => id === picks.part) || PARTS[n > 1 ? 0 : 1];

// What the chart shows of them, over their updates or over the hours they trained. The one that is
// marked lies on top, beside the first, and the others are grey.
function charted(told, picks, lift) {
  const {runs} = told, says = runs.find(r => r.measures.some(m => m.key === picks.measure)) || runs.find(r => r.measures.length), m = says?.measures.find(x => x.key === picks.measure) || says?.measures[0];
  const across = picks.across === "hours" ? "hours" : "update", raised = runs.find(r => r.key === lift);
  const lines = !m ? [] : runs.map((run, i) => { const faint = raised && run !== raised && i; return {xs: run.series[across] || [], ys: run.series[m.key] || [], colour: faint ? "var(--edge)" : INKS[i], width: faint ? 1.4 : run === raised ? 4 : 2.6, name: run.name, tag: no(i), says: v => shown(v, m.digits), run}; });
  if (raised) lines.sort((a, b) => (b.run === raised) - (a.run === raised));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across === "update" ? Math.max(...runs.filter(r => r.alive).map(r => r.of || 0), 0) : 0) || 1;
  return {says, m, across, lines, xMax};
}
// Its curves for reading.js. `picked` are the ticked trainings, `lift` the key of the marked one.
export function plots(model, picked, lift) {
  const told = picked.length && answered(model, picked);
  if (!told || part_of(model.picks, picked.length)[0] !== "learning") return {};
  const {m, across, lines, xMax} = charted(told, model.picks, lift);
  return m ? {curves: plotted(lines, xMax, m, across === "update" ? {} : {says: hours => `After ${fix(hours, 2)} hours`})} : {};
}

// A line for each setting that they do not share, and in it every value once.
function differing(told, picked) {
  if (picked.length < 2) return `<p class="q">Tick a second pilot, and what their trainings were told differently stands here.</p>`;
  return told.differs.map(({name, values}) => {
    const by = Map.groupBy(picked.map((_, i) => i), i => values[i]);
    return `<div class="differing"><span class="q">${esc(NAMED[name] || name)}</span><div>${[...by].map(([value, who]) => `<p>${who.map(no).join("")}<b>${esc(value)}</b></p>`).join("")}</div></div>`;
  }).join("") || `<p class="q">Nothing in what they saved</p>`;
}

// The box. `mark` is the training that is marked on the page: its name stands out in the row of names,
// and its curve among the curves. `test(r)` is what a training did on `track`, the one that is shown.
export function held(model, picked, mark, {test, track}) {
  if (!picked.length) return "";
  const did = r => { const t = test(r); return t ? [`<span class="held-fig"><b>${tenth(t.share)}</b> %</span><span class="held-fig"><b>${fix(t.run_s, 2)}</b> s</span>`, `${r.name}: ${tenth(t.share)} % flew clean, three laps in ${fix(t.run_s, 2)} s`] : [`<span class="held-fig">–</span>`, `${r.name}: no result on this track`]; };
  const {picks, sizes} = model, told = answered(model, picked), [part, , hue] = part_of(picks, picked.length), lift = picked.includes(mark) ? mark.key : "";
  const names = (track ? `<span class="held-on">On ${esc(track.title)}</span>` : "") + picked.map((r, i) => `<span class="held-one${r === mark ? " on" : ""}"><button data-pilot="${esc(r.key)}" aria-pressed="${r === mark}" title="${esc(track ? did(r)[1] : r.name)}">${no(i)}<b class="cut">${esc(r.name)}</b>${track ? did(r)[0] : ""}</button><button class="untick" data-drop="${esc(r.key)}" aria-label="Untick ${esc(r.name)}" title="Untick it">${icon("shut", "small")}</button></span>`).join("");
  const drawn = told && part === "learning" ? charted(told, picks, lift) : null, n = told?.differs.length;
  const pick = (id, name, some, now) => `<select data-pick="${id}" aria-label="${name}">${some.map(([key, says]) => `<option value="${esc(key)}"${key === now ? " selected" : ""}>${esc(says)}</option>`).join("")}</select>`;
  // At the right of its head: how much differs, or what the chart shows and what runs along its bottom.
  const says = !told ? "" : part === "differs" ? picked.length > 1 && n ? `<span class="cut">${count(n)} setting${n === 1 ? " differs" : "s differ"}, all else is the same</span>` : ""
    : drawn.m ? pick("measure", "What the chart shows", drawn.says.measures.map(m => [m.key, m.name]), drawn.m.key) + pick("across", "What runs along the bottom", ACROSS, drawn.across) : "";
  const body = !told ? `<div class="in"></div>`
    : part === "differs" ? `<div class="in scroll" data-keep="differs">${differing(told, picked)}</div>`
    : drawn.m ? `<div class="fit" data-fit="curves" data-read="curves">${chart({...sized(sizes, "curves", 1040, 170), lines: drawn.lines, xMax: drawn.xMax, xName: drawn.across === "update" ? "updates" : "hours", equals: true, whole: drawn.m.whole})}</div>`
    : `<div class="empty">${icon("training")}<b>None of them has printed any numbers</b></div>`;
  return `<section class="p stage held-of as-${part}" aria-label="Ticked pilots, held against each other"><div class="h views ${hue}">${tabs(PARTS.map(([id, name]) => [id, name]), part, "part", "What is shown of those that are ticked")}<i class="hatch ${hue}"></i><div class="right">${says}${button("Clear", ` data-clear title="Untick all of them"`, {look: "small", sign: "shut"})}</div></div><div class="held-who">${names}</div>${body}</section>`;
}
