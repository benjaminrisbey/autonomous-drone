// The Compare screen: up to three runs side by side. Their curves on one chart, the settings
// they were told differently, and whether the later ones did better than the first in their
// tests, by a rule that is written out.

import {ACCENT, SECOND, THIRD, apart, brief, chart, count, esc, fix, flag, percent, seg, shown, sized} from "./draw.js";
import {icon} from "./icons.js";
import {better, judged, measured} from "./now.js";
import {clean} from "./order.js";
import {big} from "./reading.js";

// Not green, yellow or red: on these screens those say how something is doing.
export const COLOURS = [ACCENT, SECOND, THIRD];
const ACROSS = [["update", "By update"], ["hours", "By hours"]];
const swatch = i => `<i class="dot" style="background:${COLOURS[i]}"></i>`;
const named = (run, i) => `<span class="named">${swatch(i)}<b class="long">${esc(run.name)}</b></span>`;

function slots(model) {
  const told = model.compare, all = model.state.runs;
  const slot = i => {
    const run = told.runs[i], says = ["First", "Second", "Third"][i];
    const option = r => `<option value="${esc(r.key)}"${run && r.key === run.key ? " selected" : ""}>${esc(r.key)}</option>`;
    const about = run && [model.state.race?.made_by === run.name ? "Standard pilot" : "", run.tests.length ? `${brief(run.heard)}, ${percent(clean(run))} clean` : run.alive ? `${run.banner}, ${percent(run.share)}` : `${run.banner} ${brief(run.heard)}`].filter(Boolean).join(", ");
    // The drop-down lies unseen over the whole box, for its own text would be cut where a name is long.
    return `<div class="slot"><label>${run ? swatch(i) : icon("plus", "small")}<span class="two"><b class="long">${esc(run ? run.key : "Add a run")}</b>${run ? `<span class="q xs long" title="${esc(apart(run))}">${esc(about)}</span>` : ""}</span><select data-slot="${i}" aria-label="${says} run">${run ? "" : `<option value="">Add a run</option>`}${all.map(option).join("")}</select></label>${i && run ? `<button class="btn bare only" data-drop="${i}" aria-label="Take ${esc(run.name)} away">${icon("shut", "small")}</button>` : ""}</div>`;
  };
  return `<div class="slots">${[0, 1, 2].filter(i => i <= told.runs.length).map(slot).join("")}</div>`;
}

// What the chart shows of the runs, over their updates or over the hours they trained.
function charted(model) {
  const told = model.compare, first = told.runs[0];
  const m = first.measures.find(x => x.key === model.picks.measure) || first.measures[0];
  const across = model.picks.across === "hours" ? "hours" : "update";
  const lines = !m ? [] : told.runs.map((run, i) => ({xs: run.series[across] || [], ys: run.series[m.key] || [], colour: COLOURS[i], width: 2, name: run.name}));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across === "update" ? first.of || 0 : 0) || 1;
  return {told, first, m, across, lines, xMax};
}

// Its curves for reading.js.
export function plots(model) {
  if (!model.compare?.runs.length) return {};
  const {m, across, lines, xMax} = charted(model);
  return m ? {curves: big(lines, xMax, m, across === "update" ? undefined : hours => `After ${fix(hours, 2)} hours`)} : {};
}

function curves(model) {
  const {told, first, m, across, lines, xMax} = charted(model);
  if (!m) return `<section class="p curve"><div class="empty">${icon("training")}<b>${esc(first.name)} has printed no numbers</b></div></section>`;
  // The table under the chart holds the numbers that a training prints. Those of its journal are
  // for the chart.
  const printed = first.measures.filter(x => !x.inner), unit = x => x.unit === "a second" ? `${x.name}/s` : x.name;
  const head = `<div class="tr hd"><span>${told.runs.some(r => r.alive) ? "Now" : "At last"}</span>${printed.map(x => `<span class="fig" title="${esc(x.says)}">${esc(unit(x))}</span>`).join("")}<span class="fig">Flew clean</span></div>`;
  const rows = told.runs.map((run, i) => `<div class="tr">${named(run, i)}${printed.map(x => `<span class="fig">${shown(run.now[x.key], x.digits)}</span>`).join("")}<span class="fig">${percent(clean(run))}</span></div>`).join("");
  return `<section class="p curve"><div class="ways">${measured(first.measures, m.key)}<span class="q cut" title="${esc(m.says)}">${esc(better(m))}</span><span class="grow"></span>${seg(ACROSS, across, "across", "What runs along the bottom")}</div>
<div class="fit" data-fit="curves" data-read="curves">${chart({...sized(model.sizes, "curves", 766, 404), lines, xMax, xName: across === "update" ? "updates" : "hours", equals: true, whole: m.whole})}</div></section>
<section class="p stands"><div class="scroll" data-keep="stands" style="--numbers:${printed.length + 1}">${head}${rows}</div></section>`;
}

const heads = (first, told) => `<div class="tr hd"><span>${first}</span>${told.runs.map(named).join("")}</div>`;

function verdicts(told) {
  const [first, ...others] = told.runs;
  const rows = others.map((run, i) => {
    const j = told.judged[i], tested = run.tests.length && first.tests.length;
    if (!tested) return `<div class="between">${named(run, i + 1)}<span class="q">Not tested yet</span></div>`;
    return `<div class="between">${named(run, i + 1)}${flag(j ? j.look : "n", j ? j.word : "Not comparable")}</div>${judged(run.tests, {judged: j, tracks: Object.fromEntries(first.tests.map(t => [t.circuit, t]))}, `held-${i}`)}`;
  }).join("");
  return `<section class="p verdicts"><div class="h" title="${esc(told.rule)}"><h2>Is it better?</h2>${others.length ? `<span class="q cut">than ${esc(first.name)}</span>` : ""}</div>${rows || `<p class="q">Add a second run</p>`}</section>`;
}

function tests(told) {
  const tracks = [];
  for (const run of told.runs) for (const t of run.tests) if (!tracks.some(x => x.circuit === t.circuit)) tracks.push(t);
  if (!tracks.length) return `<section class="p theirs"><div class="h"><h2>Tests</h2></div><p class="q">None of them has been tested</p></section>`;
  const cell = f => f ? `<span title="${count(f.finished)} of ${count(f.drones)} flew clean">${percent(f.share)} <i class="q s">${fix(f.run_s, 2)} s</i></span>` : `<span class="q">–</span>`;
  const rows = tracks.map(t => `<div class="tr"><span class="q cut">${esc(t.title)}</span>${told.runs.map(run => cell(run.tests.find(x => x.circuit === t.circuit))).join("")}</div>`).join("");
  return `<section class="p theirs" style="--runs:${told.runs.length}"><div class="h"><h2>Tests</h2><span>flew clean, best three laps</span></div>${heads("Track", told)}${rows}</section>`;
}

function differs(told) {
  const rows = told.differs.map(d => `<div class="tr"><span class="q">${esc(d.name)}</span>${d.values.map((v, i) => `<span${i && v !== d.values[0] ? ` class="warn"` : ""}>${esc(v)}</span>`).join("")}</div>`).join("");
  const same = `<p class="q">${told.runs.length > 1 ? "Nothing in what they saved" : "Add a second run"}</p>`;
  return `<section class="p differs" style="--runs:${told.runs.length}"><div class="h"><h2>What differs</h2>${told.differs.length ? `<span>${told.differs.length}</span>` : ""}</div>${rows ? heads("Setting", told) + rows : same}</section>`;
}

export function compare(model) {
  const told = model.compare;
  if (!told.runs.length) return `<div class="empty">${icon("compare")}<b>No runs to compare yet</b></div>`;
  return `<div class="page compare" id="compare"><div class="mid" data-keep="mid"><div class="hh top-of"><h1 class="n3">Compare</h1><span class="grow"></span><button class="btn" data-copy="link">${icon("copy", "small")}Copy link</button></div>${slots(model)}${curves(model)}</div>
<aside class="rail" data-keep="rail">${verdicts(told)}${tests(told)}${differs(told)}</aside></div>`;
}
