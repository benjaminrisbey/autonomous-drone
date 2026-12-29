// Over time: every training where it ended and as high as its drones flew clean, with a line to the
// one that it went on from. Under it the way to one of them, step by step: what was new in each
// training, and what that gave on the track.

import {day, toned, untested} from "./cards.js";
import {esc, fix, real, signed, sized, tenth} from "./draw.js";
import {family, tree} from "./family.js";
import {icon} from "./icons.js";
import {GROUPS, fresh} from "./narrowing.js";
import {chip, title} from "./plates.js";

const LEGS = 7;  // of the way to a pilot, as many as stand side by side

// `all` are the trainings and `seen` those that are shown: the others are faint. `mark` is the one that
// is marked and `to` the one that the way leads to: the marked one, or one that it is a step on the
// way to. `test(r)` is what a training did on the track that the steps are of, and `human` the best
// human's three laps there.
export function story({all, seen, mark, to = mark, test, human, track, sizes, race}) {
  const groups = Object.entries(GROUPS).filter(([name]) => all.some(r => (r.group || "Racing") === name));
  const key = `${to ? `<span class="key">${chip("lime")}The line of ${esc(to.name)}</span>` : ""}${groups.length > 1 ? groups.map(([name, shade]) => `<span class="key">${chip(shade)}${name.split(" ")[0]}</span>`).join("") : ""}<span class="key"><i class="cross"></i>never tested</span>`;
  // As many steps as there is room for: the last ones, or from the marked one on where that is an earlier one.
  const line = to ? tree(all)(to).reverse() : [], from = Math.min(Math.max(0, line.length - LEGS), Math.max(0, line.indexOf(mark))), shown = line.slice(from, from + LEGS), after = line.length - from - shown.length;
  const then = `<i class="then">${icon("next", "small")}</i>`;
  const leg = (r, i) => {
    const t = test(r), was = i ? test(shown[i - 1]) : from ? test(line[from - 1]) : null, is = r === mark;
    const more = t && was ? 100 * (t.share - was.share) : null, quicker = t && was ? t.run_s - was.run_s : null;
    const result = t ? `<span class="st-fig"><b class="big">${tenth(t.share)}</b><span>%</span>${more == null ? "" : `<b class="${more > 0 ? "good" : more < 0 ? "bad" : "q"}">${signed(more, 1)}</b>`}</span><span class="st-fig laps"><b>${fix(t.run_s, 2)} s</b>${quicker == null ? "" : `<span class="${toned(quicker)}">${signed(quicker, 2)}</span>`}</span>` : `<span class="q st-none">${r.tests.length ? "not on this track" : esc(untested(r))}</span>`;
    return `<button class="leg${is ? " on" : ""}" data-pilot="${esc(r.key)}"${is ? ` aria-current="true"` : ""}>${title(r.name)}<span class="s q">${esc(r.alive ? "now" : day(r))}</span>${result}<span class="st-new">${esc(fresh(r) || (r.parent ? "no new settings" : "from scratch"))}</span></button>`;
  };
  // Those that there is no room for: a press goes one step on among them.
  const more = (n, says, r) => `<button class="leg beyond" data-pilot="${esc(r.key)}" title="${esc(r.name)}"><b class="big">+${n}</b><span class="s q">${says}</span></button>`;
  const steps = line.length ? `<div class="legs-of"><div class="between s"><b>The way to ${esc(to.name)}, step by step</b><span class="q cut">what was new in each${track ? `, and what it gave on ${esc(track.title)}` : ""}${real(human) ? `. Best human ${fix(human, 2)} s` : ""}</span></div><div class="legs">${from ? more(from, "earlier", line[from - 1]) + then : ""}${shown.map(leg).join(then)}${after ? then + more(after, "later", line[from + LEGS]) : ""}</div></div>` : "";
  return `<div class="in-story"><div class="dark"><div class="keys-of"><span class="q">up: flew clean on its tracks, %. Across: the day it ended</span>${key}</div><div class="fit" data-fit="family">${family({...sized(sizes, "family", 1060, 290), runs: all, seen, on: mark, end: to, groups: GROUPS, race})}</div></div>${steps}</div>`;
}
