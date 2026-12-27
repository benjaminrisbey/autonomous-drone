// The Compare screen: up to three runs side by side. Their curves on one chart, the settings
// they were told differently, and whether the later ones did better than the first in their
// tests, by a rule that is written out.

import {INK, BLU_TEXT, MAG, esc, fix, count, shown, apart, flag, reasons, sized, chart} from "./draw.js";
import {switcher, measured, better} from "./now.js";
import {big} from "./reading.js";

// Not green, yellow or red: on these screens those say how something is doing.
export const COLOURS = [INK, BLU_TEXT, MAG];
const ACROSS = [{key: "update", name: "By update"}, {key: "hours", name: "By hours of training"}];
const swatch = i => `<i class="swatch" style="background:${COLOURS[i]}"></i>`;
const named = (run, i) => `<div class="named">${swatch(i)}<b class="nm">${esc(run.name)}</b></div>`;

function slots(model) {
  const told = model.compare, all = model.state.runs;
  const slot = i => {
    const run = told.runs[i], says = ["First", "Second", "Third"][i];
    const option = r => `<option value="${esc(r.key)}" ${run && r.key === run.key ? "selected" : ""}>${esc(r.key)}</option>`;
    const name = model.still || !all.length ? `<div class="mid">${esc(run ? run.name : "–")}</div>`
      : `<select data-slot="${i}" aria-label="${says}">${i ? `<option value="">none</option>` : ""}${all.map(option).join("")}</select>`;
    const tries = run && (apart(run) || run.line);
    const about = run ? `<div class="is">${flag(run.look, run.banner)}<div class="cut" title="${esc(tries)}">${esc(tries)}</div></div>` : `<div class="k">Choose a run.</div>`;
    // A label, so that a press anywhere in the box is one on its drop-down.
    return `<label class="slot"><i style="background:${COLOURS[i]}"></i><div><div class="k">${says}</div>${name}${about}</div></label>`;
  };
  return `<div class="p chosen"><div class="h">Compared</div><div class="slots">${[0, 1, 2].map(slot).join("")}</div></div>`;
}

// What the chart shows of the runs, over their updates or over the hours they trained.
function charted(model) {
  const told = model.compare, first = told.runs[0];
  const m = first.measures.find(x => x.key === model.picks.measure) || first.measures[0];
  const across = ACROSS.find(a => a.key === model.picks.across) || ACROSS[0];
  const lines = !m ? [] : told.runs.map((run, i) => ({xs: run.series[across.key] || [], ys: run.series[m.key] || [], colour: COLOURS[i], width: i ? 2 : 3, name: run.name}));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across.key === "update" ? first.of || 0 : 0) || 1;
  return {told, first, m, across, lines, xMax};
}

// Its curves for reading.js.
export function plots(model) {
  if (!model.compare?.runs.length) return {};
  const {m, across, lines, xMax} = charted(model);
  return m ? {curves: big(lines, xMax, m, across.key === "update" ? undefined : hours => `After ${fix(hours, 2)} hours`)} : {};
}

function curves(model) {
  const {told, first, m, across, lines, xMax} = charted(model);
  if (!m) return `<div class="p curves"><div class="h">Their curves</div><div class="note">${esc(first.name)} has printed no numbers.</div></div>`;
  // The table under the chart holds the numbers that a training prints. Those of its journal are
  // for the chart. Its cells come run by run: in a narrow panel each run is a column of it.
  const printed = first.measures.filter(x => !x.inner);
  const head = ["Run", "Where it stands", ...printed.map(x => x.name)].map(name => `<div class="hd">${esc(name)}</div>`).join("");
  const rows = told.runs.map((run, i) => `${named(run, i)}<div>${esc(run.tag)}</div>${printed.map(x => `<div><b>${shown(run.now[x.key], x.digits)}</b></div>`).join("")}`).join("");
  return `<div class="p curves"><div class="h" title="${esc(m.says)}">${measured(first.measures, m.key)}<span>${esc(better(m))}</span></div>
<div class="ways">${switcher(ACROSS, across.key, "across")}</div>
<div class="fit" data-fit="curves" data-read="curves">${chart({...sized(model.sizes, "curves", 1238, 484), lines, xMax, xName: across.key === "update" ? "updates" : "hours", equals: true, whole: m.whole})}</div>
<div class="stands" style="--numbers:${printed.length};--rows:${printed.length + 2};--runs:${told.runs.length}">${head}${rows}</div></div>`;
}

function differs(told) {
  const head = `<div class="tr hd"><div>They were told</div>${told.runs.map(named).join("")}</div>`;
  const rows = told.differs.map(d => `<div class="tr"><div class="q">${esc(d.name)}</div>${d.values.map(v => `<div><b>${esc(v)}</b></div>`).join("")}</div>`).join("");
  const same = `<div class="note">${told.runs.length > 1 ? "Nothing in what they saved." : "Choose a second run."}</div>`;
  return `<div class="p differs" style="--runs:${told.runs.length}"><div class="h">What differs</div>${rows ? `${head}<div class="scroll" data-keep="differs">${rows}</div>` : same}</div>`;
}

function verdicts(told) {
  const first = told.runs[0];
  const rows = told.judged.map((j, i) => {
    const run = told.runs[i + 1];
    const cannot = run.tests.length && first.tests.length ? "They flew no track in common." : "Both must have been tested.";
    return `<div class="judged"><div class="than">${named(run, i + 1)}${flag(j ? j.look : "n", j ? j.word : "Cannot be told")}<div>${esc(j ? j.than : "against")} ${esc(first.name)}</div></div>${j ? reasons(j) : `<div class="k">${cannot}</div>`}</div>`;
  }).join("");
  const none = `<div class="note">Choose a second run.</div>`;
  return `<div class="p verdicts"><div class="h" title="${esc(told.rule)}">Is it better?</div>${rows ? `<div class="scroll" data-keep="better">${rows}</div>` : none}</div>`;
}

function tests(told) {
  const tracks = [];
  for (const run of told.runs) for (const t of run.tests) if (!tracks.some(x => x.circuit === t.circuit)) tracks.push(t);
  const head = `<div class="tr hd"><div>Run</div>${tracks.map(t => `<div>${esc(t.title)}</div>`).join("")}</div>`;
  const cell = f => f ? `<b>${count(f.finished)}</b> clean, ${fix(f.run_s, 2)} s` : `<span class="q">not flown</span>`;
  const rows = told.runs.map((run, i) => `<div class="tr">${named(run, i)}${tracks.map(t => `<div>${cell(run.tests.find(x => x.circuit === t.circuit))}</div>`).join("")}</div>`).join("");
  const records = tracks.filter(t => t.records.length).map(t => `${esc(t.title)} ` + t.records.map(r => fix(r.s, 2)).join(", ")).join(" &nbsp;·&nbsp; ");
  return `<div class="p theirs" style="--tracks:${tracks.length}"><div class="h">Their tests</div>${tracks.length ? `${head}${rows}${records ? `<div class="k beat">Best human, s: ${records}</div>` : ""}` : `<div class="note">None of them has been tested.</div>`}</div>`;
}

export function compare(model) {
  const told = model.compare;
  if (!told || !told.runs.length) return `<div class="main compare" id="compare"><div class="p"><div class="note">${model.state.runs.length ? "Reading the runs…" : "There are no runs to compare yet."}</div></div></div>`;
  return `<div class="main compare" id="compare"><div class="col wide">${slots(model)}${curves(model)}</div><div class="col side">${differs(told)}${verdicts(told)}${tests(told)}</div></div>`;
}
