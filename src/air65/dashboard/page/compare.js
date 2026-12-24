// The Compare screen: up to three runs side by side. Their curves on one chart, the settings
// they were told differently, and whether the later ones did better than the first in their
// tests, by a rule that is written out.

import {INK, BLU_TEXT, MAG, SOFT, LINE, FAINT, BAR, esc, fix, count, shown, chart} from "./draw.js";
import {switcher, switchers, rows as buttonRows, SECOND_ROW, better} from "./now.js";

// Not green, yellow or red: on these screens those say how something is doing.
export const COLOURS = [INK, BLU_TEXT, MAG];
const ACROSS = [{key: "update", name: "By update"}, {key: "hours", name: "By hours of training"}];
const WIDE = 1238;  // the width of the chart and of the table under it
const swatch = (i, w = 14, h = 14) => `<i style="display:inline-block;width:${w}px;height:${h}px;background:${COLOURS[i]};flex-shrink:0"></i>`;

function slots(model) {
  const told = model.compare, all = model.state.runs;
  const slot = i => {
    const run = told.runs[i], says = i ? "Held against the first" : "The one the others are held against";
    const option = r => `<option value="${esc(r.key)}" ${run && r.key === run.key ? "selected" : ""}>${esc(r.key)}</option>`;
    const name = model.still || !all.length ? `<div class="mid">${esc(run ? run.name : "–")}</div>`
      : `<select data-slot="${i}" style="font:inherit;font-weight:800;font-size:24px;line-height:28px;border:0;background:none;color:inherit;margin-left:-4px;max-width:330px;cursor:pointer">${i ? `<option value="">none</option>` : ""}${all.map(option).join("")}</select>`;
    const about = run ? `<div class="row" style="gap:8px;align-items:center;white-space:nowrap;overflow:hidden"><div class="tag s ${run.look}" style="border-width:0">${esc(run.banner)}</div><div style="overflow:hidden;text-overflow:ellipsis">${esc(run.tries.join(", ") || run.line)}</div></div>` : `<div class="k">Choose a run to hold against the first.</div>`;
    return `<div class="row grow" style="gap:12px;border:1px solid ${LINE};height:92px">${swatch(i, 8, 90)}<div class="col grow" style="justify-content:space-between;padding:8px 10px 8px 0;min-width:0"><div class="k">${says}</div>${name}${about}</div></div>`;
  };
  return `<div class="p" style="height:150px"><div class="h" style="margin-bottom:10px">Compared<span>up to three runs</span></div><div class="row" style="gap:6px">${[0, 1, 2].map(slot).join("")}</div></div>`;
}

function curves(model) {
  const told = model.compare, first = told.runs[0];
  const m = first.measures.find(x => x.key === model.picks.measure) || first.measures[0];
  const across = ACROSS.find(a => a.key === model.picks.across) || ACROSS[0];
  if (!m) return `<div class="p grow"><div class="h">Their curves</div><div class="note" style="margin-top:12px">${esc(first.name)} has printed no numbers.</div></div>`;
  const lines = told.runs.map((run, i) => ({xs: run.series[across.key] || [], ys: run.series[m.key] || [], colour: COLOURS[i], width: i ? 2 : 3, name: run.name}));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across.key === "update" ? first.of || 0 : 0) || 1;
  // The table under the chart is as wide as the chart: the name of the spread is the long one.
  // It holds the numbers that a training prints. Those of its journal are for the chart.
  const printed = first.measures.filter(x => !x.inner);
  const name = 200, stands = 290, each = Math.min(100, Math.floor((WIDE - name - stands - 50) / printed.length));
  const wide = x => x.key === "spread" ? each + 50 : each;
  const head = `<div class="tr hd"><div style="width:${name}px">Run</div><div style="width:${stands}px">Where it stands</div>${printed.map(x => `<div style="width:${wide(x)}px">${esc(x.name)}</div>`).join("")}</div>`;
  const rows = told.runs.map((run, i) => `<div class="tr"><div class="row" style="width:${name}px;gap:10px;align-items:center">${swatch(i)}<b style="font-weight:800">${esc(run.name)}</b></div><div style="width:${stands}px;padding-right:10px">${esc(run.tag)}</div>${printed.map(x => `<div style="width:${wide(x)}px"><b style="font-weight:700">${shown(run.now[x.key], x.digits)}</b></div>`).join("")}</div>`).join("");
  return `<div class="p grow"><div class="h">${esc(m.name)}<span>${esc(better(m))}</span></div>
<div class="row" style="justify-content:space-between;align-items:flex-start">${switchers(first.measures, m.key)}<div style="margin-top:10px">${switcher(ACROSS, across.key, "across")}</div></div>
${chart({w: WIDE, h: 520 - SECOND_ROW * (buttonRows(first.measures) - 1), lines, xMax, xName: across.key === "update" ? "updates" : "hours", equals: true, whole: m.whole})}
<div class="note" style="margin:6px 0 10px;height:20px;overflow:hidden">${esc(m.says)}</div>${head}${rows}</div>`;
}

function differs(told) {
  const wide = Math.floor((570 - BAR - 200) / told.runs.length);  // beside the 200 of what they were told
  const head = `<div class="tr hd" style="height:34px"><div style="width:200px">They were told</div>${told.runs.map((run, i) => `<div class="row" style="width:${wide}px;gap:8px;align-items:center">${swatch(i, 10, 10)}<b style="font-weight:800;color:${INK};font-size:15px">${esc(run.name)}</b></div>`).join("")}</div>`;
  const rows = told.differs.map(d => `<div class="tr" style="height:auto;min-height:36px;padding:8px 0;white-space:normal;align-items:flex-start"><div style="width:200px;padding-right:12px;color:${SOFT}">${esc(d.name)}</div>${d.values.map(v => `<div style="width:${wide}px;padding-right:10px"><b style="font-weight:700">${esc(v)}</b></div>`).join("")}</div>`).join("");
  const same = `<div class="note" style="border-top:1px solid ${FAINT};padding-top:12px">${told.runs.length > 1 ? "They were told the same in everything they saved." : "With one run there is nothing to tell apart."}</div>`;
  return `<div class="p" style="height:300px"><div class="h" style="margin-bottom:6px">What differs<span>${told.differs.length ? "everything else they were told is the same" : ""}</span></div>${head}<div class="scroll" data-keep="differs">${rows || same}</div></div>`;
}

function verdicts(told) {
  const first = told.runs[0];
  const rows = told.judged.map((j, i) => {
    const run = told.runs[i + 1];
    // Under a verdict stands what each track says; where the two cannot be judged, why not, which may take more than a line.
    const lines = j ? (j.why || j.tracks).map(t => `<div style="overflow:hidden;text-overflow:ellipsis${j.why ? ";white-space:normal" : ""}"><span style="color:${SOFT}">${esc(t.title)}:</span> ${esc(t.says)}</div>`).join("") : `<div class="k">${run.tests.length && first.tests.length ? "They flew no track in common." : "Both must have been tested."}</div>`;
    return `<div style="border-top:1px solid ${FAINT};padding:10px 0;white-space:nowrap"><div class="row" style="gap:10px;align-items:center;margin-bottom:4px">${swatch(i + 1)}<b style="font-weight:800">${esc(run.name)}</b><div class="tag s ${j ? j.look : "n"}" style="border-width:0">${esc(j ? j.word : "Cannot be told")}</div><div>${esc(j ? j.than : "against")} ${esc(first.name)}</div></div>${lines}</div>`;
  }).join("");
  const none = `<div class="note" style="border-top:1px solid ${FAINT};padding-top:12px">Choose a second run to hold against ${esc(first.name)}.</div>`;
  return `<div class="p" style="height:330px"><div class="h" style="margin-bottom:8px">Is it better?<span>their tests against those of ${esc(first.name)}</span></div><div class="scroll" data-keep="better">${rows || none}</div>
<div class="grow"></div><div class="note" style="padding-top:8px;border-top:1px solid ${FAINT}">${esc(told.rule)}</div></div>`;
}

function tests(told) {
  const tracks = [];
  for (const run of told.runs) for (const t of run.tests) if (!tracks.some(x => x.circuit === t.circuit)) tracks.push(t);
  const head = `<div class="tr hd"><div style="width:150px">Run</div>${tracks.map(t => `<div style="width:${Math.floor(420 / Math.max(tracks.length, 1))}px">${esc(t.title)}</div>`).join("")}</div>`;
  const rows = told.runs.map((run, i) => `<div class="tr"><div class="row" style="width:150px;gap:10px;align-items:center">${swatch(i)}<b style="font-weight:800">${esc(run.name)}</b></div>${tracks.map(t => { const f = run.tests.find(x => x.circuit === t.circuit); return `<div style="width:${Math.floor(420 / tracks.length)}px">${f ? `<b style="font-weight:700">${count(f.finished)}</b> clean, ${fix(f.run_s, 2)} s` : `<span style="color:${SOFT}">not flown</span>`}</div>`; }).join("")}</div>`).join("");
  const records = tracks.filter(t => t.records.length).map(t => `${esc(t.title)}: ` + t.records.map(r => `${esc(r.who)} ${fix(r.s, 2)}`).join(", ")).join(" &nbsp;·&nbsp; ");
  return `<div class="p grow"><div class="h" style="margin-bottom:6px">Their tests<span>of 1,000 drones, and three laps in a row</span></div>${tracks.length ? head + rows + `<div class="k" style="margin-top:10px">${records ? "Times to beat, s. " + records : ""}</div>` : `<div class="note">None of them has been tested.</div>`}</div>`;
}

export function compare(model) {
  const told = model.compare;
  if (!told || !told.runs.length) return `<div class="main"><div class="p grow"><div class="note">${model.state.runs.length ? "Reading the runs…" : "There are no runs to compare yet."}</div></div></div>`;
  return `<div class="main"><div class="col grow" style="gap:12px;min-width:0">${slots(model)}${curves(model)}</div><div class="col" style="width:604px;gap:12px">${differs(told)}${verdicts(told)}${tests(told)}</div></div>`;
}
