// The Pilots screen: every pilot that was tested, grouped by how it was tested, with the times
// to beat, and each one against the pilot that the race window flies.

import {INK, BLU_TEXT, GRN_TEXT, MAG, OFF, SOFT, FAINT, BAR, esc, fix, count, real, scatter, play} from "./draw.js";
import {switcher} from "./now.js";

const SHORT = {better: "Better", worse: "Worse", mixed: "Mixed", same: "Same"};
const TABLE = 1238 - BAR;  // the width there is for the table's columns
const OTHERS = 570 - BAR;  // and for those of the other tests
// The columns of one track: a replay, how many flew clean, three laps, and the best three.
const widths = tracks => {
  const each = tracks.length > 2 ? {play: 30, clean: 94, laps: 58, best: 50} : {play: 30, clean: 116, laps: 70, best: 62};
  const track = each.play + each.clean + each.laps + each.best, when = 112, against = 112;  // "yesterday 22:16" whole
  return {...each, track, when, against, name: Math.max(200, Math.min(420, TABLE - when - against - track * tracks.length))};
};

function flown(t, replay, wide) {
  const shows = `<div class="row" style="width:${wide.play}px;align-items:center">${replay ? play(replay) : ""}</div>`;
  if (!t) return `${shows}<div style="width:${wide.clean + wide.laps + wide.best}px;color:${SOFT}">not flown</div>`;
  const bar = `<div style="width:44px;height:8px;background:${OFF};margin-right:8px;position:relative;flex-shrink:0"><i style="position:absolute;left:0;top:0;height:8px;width:${(44 * t.share).toFixed(0)}px;background:${INK}"></i></div>`;
  return `${shows}<div class="row" style="width:${wide.clean}px;align-items:center">${bar}<b style="font-weight:700">${count(t.finished)}</b>${t.drones === 1000 ? "" : `&nbsp;of ${count(t.drones)}`}</div>
<div style="width:${wide.laps}px"><b style="font-weight:700;color:${t.beats.length ? GRN_TEXT : INK}">${fix(t.run_s, 2)}</b></div><div style="width:${wide.best}px;color:${SOFT}">${fix(t.best_run_s, 2)}</div>`;
}

function line(row, tracks, wide) {
  const j = row.against;
  const verdict = row.racing ? `<div class="tag s" style="color:${MAG}">Race window</div>` : j ? `<div class="tag s ${j.look}" style="border-width:0">${SHORT[j.verdict]}</div>` : "";
  const name = `<b style="font-weight:800">${esc(row.name)}</b>${row.parent ? ` <span style="color:${SOFT}">from ${esc(row.parent)}</span>` : ""}${row.tries.length ? " &nbsp;" + esc(row.tries.join(", ")) : ""}`;
  const cells = tracks.map(t => flown(row.tracks[t.circuit], row.replays.find(r => r.track === t.full), wide)).join("");
  return `<div class="tr"${row.key ? ` data-run="${esc(row.key)}" tabindex="0" role="link" style="cursor:pointer"` : ""}><div style="width:${wide.name}px;padding-right:10px">${name}</div><div style="width:${wide.when}px;color:${SOFT}">${esc(row.when || "")}</div>${cells}<div class="row" style="width:${wide.against}px">${verdict}</div></div>`;
}

function table(told) {
  const tracks = told.tracks, wide = widths(tracks);
  const titles = `<div class="tr hd" style="height:26px"><div style="width:${wide.name + wide.when + wide.play}px"></div>${tracks.map(t => `<div style="width:${wide.track}px"><b style="font-weight:800;color:${INK};font-size:15px">${esc(t.title)}</b></div>`).join("")}</div>`;
  const heads = `<div class="tr hd"><div style="width:${wide.name}px">Pilot</div><div style="width:${wide.when}px">Tested</div>${tracks.map(() => `<div style="width:${wide.play}px"></div><div style="width:${wide.clean}px">Flew clean</div><div style="width:${wide.laps}px">3 laps, s</div><div style="width:${wide.best}px">Best 3</div>`).join("")}<div style="width:${wide.against}px">Against it</div></div>`;
  const groups = told.groups.map(g => `<div class="tr gr">${esc(g.how)}</div>${g.rows.map(r => line(r, tracks, wide)).join("")}`).join("");
  const beat = tracks.filter(t => t.records.length).map(t => `${esc(t.title)}: ` + t.records.map(r => `${esc(r.who)} <b style="font-weight:700;color:${INK}">${fix(r.s, 2)}</b>`).join(", ")).join(" &nbsp;·&nbsp; ");
  return `<div class="p grow"><div class="h">Pilots that were tested<span>each with 1,000 drones it never trained with, unless it says otherwise</span></div>
<div class="k" style="margin:8px 0 6px;flex-shrink:0">Times to beat for three laps in a row, in seconds. ${beat} &nbsp;·&nbsp; Green: faster than one of them. &nbsp;·&nbsp; A square with an arrow plays a replay.</div>${titles}${heads}<div class="scroll" data-keep="pilots">${groups}</div>
<div class="note" style="margin-top:8px;padding-top:8px;border-top:1px solid ${FAINT}">Only pilots of one group compare: they were tested alike. ${esc(told.rule)}</div></div>`;
}

function fast(told, picks) {
  const tracks = told.tracks, track = tracks.find(t => t.circuit === picks.track) || tracks[0];
  if (!track) return `<div class="p" style="height:476px"><div class="h">Fast against sure</div><div class="note" style="margin-top:12px">No pilot has been tested yet.</div></div>`;
  const rows = told.groups.flatMap((g, i) => g.rows.map(r => ({...r, first: i === 0}))).filter(r => r.tracks[track.circuit]);
  const like = rows.filter(r => r.first), among = like.length ? like : rows;
  const sure = Math.max(...among.map(r => r.tracks[track.circuit].share)), quick = Math.min(...among.map(r => r.tracks[track.circuit].run_s).filter(real));
  const dots = rows.map(r => {
    const t = r.tracks[track.circuit], named = r.racing || among.includes(r) && (t.share === sure || t.run_s === quick);
    return {x: t.run_s, y: 100 * t.share, colour: r.first ? INK : BLU_TEXT, ring: r.racing, name: named ? r.name : ""};
  });
  const lines = track.records.map(r => ({x: r.s, says: r.who}));
  return `<div class="p" style="height:476px"><div class="h">Fast against sure<span>up and to the left is better</span></div><div class="row" style="margin:10px 0">${switcher(tracks.map(t => ({key: t.circuit, name: t.title})), track.circuit, "track")}</div>
${scatter({w: 570, h: 350, dots, lines, xName: "three laps in a row, s", yName: "flew clean, of 100"})}
<div class="row" style="gap:18px;margin-top:6px;white-space:nowrap"><div class="row" style="gap:6px;align-items:center"><i style="width:10px;height:10px;background:${INK};border-radius:5px"></i>tested like the race window's pilot</div><div class="row" style="gap:6px;align-items:center"><i style="width:10px;height:10px;background:${BLU_TEXT};border-radius:5px"></i>tested otherwise</div><div class="row" style="gap:6px;align-items:center"><i style="width:10px;height:10px;border:3px solid ${MAG};border-radius:8px"></i>in the race window</div></div></div>`;
}

function racing(told) {
  const r = told.race;
  if (!r) return `<div class="p" style="height:190px"><div class="h">The race window flies</div><div class="note" style="margin-top:12px">No pilot has been put in the race window yet.</div></div>`;
  const tracks = told.tracks.filter(t => r.tracks[t.circuit]);
  const rows = tracks.map(t => { const f = r.tracks[t.circuit]; return `<div class="kv"><span>${esc(t.full)}</span><b>${count(f.finished)} of ${count(f.drones)} clean, three laps in ${fix(f.run_s, 2)} s</b></div>`; }).join("");
  const made = r.made_by ? r.made_by === r.name ? "its training's own name" : `the pilot that the training ${r.made_by} made` : "no training here made this file";
  const shows = r.replays.length ? `<div class="row" style="gap:18px;align-items:center;height:36px;border-top:1px solid ${FAINT}"><span class="k">Replays</span>${r.replays.map(x => play(x, x.track.split(", ").pop())).join("")}</div>` : "";
  return `<div class="p" style="height:${134 + 28 * tracks.length + (shows ? 36 : 0)}px"><div class="h">The race window flies<span>put there ${esc(r.when || "")}</span></div><div class="row" style="align-items:baseline;gap:12px;margin:8px 0 4px;white-space:nowrap"><div class="big">${esc(r.name)}</div><div>${esc(made)}</div></div><div class="k" style="margin-bottom:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(r.how)}</div>${rows}${shows}</div>`;
}

function others(told) {
  const tracks = told.tracks, name = tracks.length > 2 ? 200 : 250, each = Math.floor((OTHERS - name) / Math.max(tracks.length, 1));
  const rows = told.others.map(o => `<div class="tr" style="height:30px"><div style="width:${name}px;padding-right:10px"><b style="font-weight:700">${esc(o.name)}</b> <span style="color:${SOFT}">in ${esc(o.log)}.log</span></div>${tracks.map(t => { const f = o.tracks[t.circuit]; return `<div style="width:${each}px">${f ? `${count(f.finished)} of ${count(f.drones)}` : ""}</div>`; }).join("")}</div>`).join("");
  return `<div class="p grow"><div class="h" style="margin-bottom:6px">Other tests in the logs<span>${told.others.length} that did not end a training</span></div><div class="tr hd"><div style="width:${name}px">What its log calls it</div>${tracks.map(t => `<div style="width:${each}px">${esc(t.title)}</div>`).join("")}</div><div class="scroll" data-keep="others">${rows}</div></div>`;
}

export function pilots(model) {
  const told = model.pilots;
  if (!told) return `<div class="main"><div class="p grow"><div class="note">Reading the tests…</div></div></div>`;
  return `<div class="main">${table(told)}<div class="col" style="width:604px;gap:12px">${fast(told, model.picks)}${racing(told)}${others(told)}</div></div>`;
}
