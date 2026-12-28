// The flights as cards to choose from, as text: on each the pipes of its track with the way that was
// really flown, and beside them all that there is to say of the one that is marked. The steps before
// them, seasons and tracks, are in season-cards.js. What sifts them is always in sight. What a press or a key does there is in flight-picker.js.

import {esc, fix, real} from "./draw.js";
import {flownOn} from "./drawings.js";
import {ENDS, FILTERS, LAST, by, ended, found, named, simulated, wrong} from "./finding.js";
import {human} from "./fly-parts.js";
import {icon} from "./icons.js";
import {standing} from "./order.js";
import {bar, big, button, field, flag, keys} from "./plates.js";
import {COLOURS, PLACES, anywhere, back, facts, seasons, seasonsOf, step, titled, tracks, words} from "./season-cards.js";
import {chosen, counted, meets, picked} from "./sieve.js";

const FELL = {lost: "Lost", pipe: "Hit", video: "No video", missed: "Missed", stopped: "Stopped", battery: "Battery"};
export const TABS = [["", "All"], ["went=well", "Went well"], ["went=wrong", "Went wrong"], ["flown=real", "Real"]];
const DAYS = [[":0", "Today"], ["1:1", "Yesterday"], [":7", "Last 7 days"], [":30", "Last 30 days"]];
const LIMITS = [["score=90:", "Score over 90"], ["score=75:", "Score over 75"], ["score=:50", "Score under 50"], ["laps=:9", "Laps under 9 s"], ["laps=:10", "Laps under 10 s"], ["laps=:12", "Laps under 12 s"], ["top=6:", "Over 6 m/s"], ["top=8:", "Over 8 m/s"], ["air=:5", "Air under 5 cm"], ["air=10:", "Air over 10 cm"]];
const FASTEST = 8, SPEED = {wide: 236, high: 60, cell: 5};  // m/s at least at the top of the columns, and their size
const LAPS = 3;  // of a flight that has more, its quickest ones in a row

const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";
const cut = (within, id) => within.split("~").filter(one => one && one.startsWith("days=") === (id === "days")).join("~");

// The tab that what is chosen stands for, or null where it is none of them.
export function tabbed(only) {
  const on = chosen(only).filter(([id]) => id === "went" || id === "flown").map(one => one.join("="));
  return on.length ? TABS.find(([word]) => on.length === 1 && word === on[0])?.[0] ?? null : "";
}
// What is chosen once a tab was pressed, and once a drop-down says something else.
export const turned = (only, tab) => { const free = picked(picked(only, "went", ""), "flown", ""); return tab ? [free, tab].filter(Boolean).join("~") : free; };
export const limited = (within, id, said) => [cut(within, id === "days" ? "" : "days"), said].filter(Boolean).join("~");

// ---- The drop-downs over the cards. Each says how many there would be.

function option(value, says, n, on, over = false) { return `<option value="${esc(value)}"${n == null ? "" : ` data-n="${n}"`}${over ? " data-over" : ""}${on ? " selected" : ""}>${esc(says)}</option>`; }
function picker(id, name, colour, set, options) {
  return `<div class="picker ${colour}${set ? " set" : ""}"><label for="p-${id}">${name}</label><select id="p-${id}" data-pick="${id}">${options.join("")}</select></div>`;
}
// Every season with its tracks, so that one press leads straight to either.
function places(model, left) {
  const {shown, shortly} = model, others = FILTERS.filter(f => !PLACES.includes(f)), n = Map.groupBy(left.filter(r => meets(r, others, shown.only)), r => r.track), flown = new Set(model.runs.map(r => r.track));
  const [on, over] = ["track", "season"].map(id => words(shown.only, id)), several = on.length > 1 ? on.length : !on.length && over.length > 1 ? over.length : 0;
  const all = seasonsOf(model).map(([id, name, some]) => [id, name, some.filter(t => flown.has(t.title))]).filter(([, , some]) => some.length), many = some => some.reduce((sum, t) => sum + (n.get(t.title)?.length || 0), 0);
  return picker("track", "Track", "lime", on.length || over.length, [option("", "Any track", null, !on.length && !over.length), ...several ? [option("+", `${several} chosen`, null, true)] : [],
    ...all.flatMap(([id, name, some]) => [option(`season=${id}`, name, many(some), !several && !on.length && over[0] === id, true), ...some.map(t => option(`track=${t.title}`, t.title === LAST ? "Log files" : shortly(t.title), many([t]), !several && on[0] === t.title))])]);
}
function pickers(model, orders) {
  const {runs, shown, shortly} = model;
  const names = named(runs, shortly), left = found(runs, {...shown, only: ""}, shortly), many = within => found(runs, {...shown, within}, shortly).length;
  const said = (id, name, any, colour) => {
    const filter = FILTERS.find(f => f.id === id), n = counted(left, FILTERS, shown.only, filter), on = chosen(shown.only).filter(([kind]) => kind === id).map(([, word]) => word);
    const all = Object.entries(names[id]).filter(([word]) => id !== "end" || n.get(word) || on.includes(word) || runs.some(r => ended(r) === word));
    return picker(id, name, colour, on.length, [option("", any, null, !on.length), ...on.length > 1 ? [option("+", `${on.length} chosen`, null, true)] : [], ...all.map(([word, [says]]) => option(word, says, n.get(word) || 0, on.length === 1 && on[0] === word))]);
  };
  const within = (id, name, any, colour, known) => {
    const now = cut(shown.within, id), others = cut(shown.within, id === "days" ? "" : "days"), with_ = said => [others, said].filter(Boolean).join("~");
    const own = now && !known.some(([said]) => said === now) ? [option("+", "As it was set", null, true)] : [];
    return picker(id, name, colour, now, [option("", any, null, !now), ...own, ...known.map(([said, says]) => option(said, says, many(with_(said)), said === now))]);
  };
  return `<div class="six">${places(model, left)}${said("pilot", "Pilot", "Any pilot", "pink")}${said("end", "How it ended", "Any way", "orange")}${within("days", "When", "Any day", "cyan", DAYS.map(([said, says]) => [`days=${said}`, says]))}${within("numbers", "Score, speed, air", "Any", "green", LIMITS)}${picker("by", "Order", "indigo", shown.by !== "score", orders.map(([value, name]) => option(value, name, null, value === shown.by)))}</div>`;
}

// ---- The cards.

const where = r => { const at = /gate (\d+), lap (\d+)/.exec(r.reason || ""); return at ? `Gate ${at[1]}, lap ${at[2]}` : ""; };
const took = r => r.best_s ? r.best_s.toFixed(2) : r.kind === "blackbox" ? "" : r.laps ? `${r.laps} lap${r.laps === 1 ? "" : "s"}` : "no lap";
function card(r, colour, {key, against, mark, two, shortly, when, best, newest}) {
  const box = r.kind === "blackbox", held = two === r.key || against === r.key, score = r.most ? r.points : "";
  const flags = [!box && !simulated(r) && flag("orange", "Real"), held ? flag("lilac", "Compare") : best.has(r.key) && !wrong(r) ? flag("ink", "Best") : newest === r.key && flag("cyan", "New")].filter(Boolean).join("");
  const at_end = key === r.key ? `<i class="big chosen">Showing</i>` : wrong(r) ? `<span class="fell">${big(FELL[ended(r)] || "Ended")}${esc(where(r))}</span>` : big(took(r));
  return `<button class="poster fl ${colour}" data-fly="${esc(r.key)}"${key === r.key ? ` aria-pressed="true"` : ""}${r.key === mark ? ` data-marked aria-current="true"` : ""}><em class="big">${score}</em><span class="between"><b class="big">${esc(box ? r.file : shortly(r.track))}</b><span class="flags">${flags}</span></span><span class="flew"><span class="cut">${esc(box ? `Flight ${r.number}` : by(r))}</span><span>${box || by(r) ? ", " : ""}${esc(when(r))}</span></span><span class="way" data-own></span><span class="between"><span>${score === "" ? (box ? "log file" : "no score") : `${big(score)} score`}</span>${at_end}</span></button>`;
}
// The picture of a flight, once its way is known. Before that it is of the pipes alone.
export const picture = (r, track, told) => track?.pipes ? flownOn(track, told?.way || [], wrong(r)) : icon("file");

// ---- The one that is marked.

// How fast it was all along, as columns of small cells, with a line where each lap begins.
function speeds({speeds: all, seconds, crossings}) {
  const {wide, high, cell} = SPEED, n = Math.floor(wide / cell), top = Math.max(FASTEST, ...all);
  const columns = Array.from({length: n}, (_, i) => { const some = all.slice(Math.floor(i * all.length / n), Math.floor((i + 1) * all.length / n) || 1); return Math.max(...some.length ? some : [all[Math.min(all.length - 1, Math.floor(i * all.length / n))]]); });
  const cells = columns.map((v, i) => Array.from({length: Math.round(v / top * high / cell)}, (_, k) => `M${i * cell} ${high - (k + 1) * cell + 1}h4v4h-4z`).join("")).join("");
  return `<svg viewBox="0 0 ${wide} ${high}" aria-hidden="true"><path d="${cells}" fill="var(--cyan)"/>${crossings.map(s => `<path d="M${(s / seconds * wide).toFixed(1)} 0V${high}" stroke="var(--lime)" stroke-width="1.500"/>`).join("")}</svg>`;
}
function lapped({laps}) {
  if (!laps.length) return "";
  const sums = laps.map((_, i) => i + LAPS <= laps.length ? laps.slice(i, i + LAPS).reduce((a, b) => a + b) : Infinity), first = laps.length > LAPS ? sums.indexOf(Math.min(...sums)) : 0, some = laps.slice(first, first + LAPS);
  return `<div class="lap-bars">${some.map((s, i) => `<div><span>Lap ${first + i + 1}</span>${bar(s / Math.max(...some), s === Math.min(...some) ? "green" : "lilac")}<b>${s.toFixed(2)}</b></div>`).join("")}</div>`;
}
function about(r, model) {
  const {runs, tracks, key, two, shortly, when, ways} = model, box = r.kind === "blackbox", way = ways.get(r.key), [says, hue] = ENDS[ended(r)];
  const record = human(tracks[r.track]?.records), here = runs.filter(one => one.track === r.track && one.best_s && r.track !== LAST).map(one => one.best_s), mine = here.length ? Math.min(...here) : null, most = 1.080 * Math.max(record || 0, r.best_s || 0, mine || 0);
  const time = (name, s, colour) => s ? `<div class="time"><span>${name}</span>${big(s.toFixed(2))}${bar(s / most, colour)}</div>` : "";
  const why = wrong(r) ? large((r.reason || "").replace(/,? ?gate \d+, lap \d+/, "").replace(/^lost: /, "")) : "";
  const kind = box ? "Log file" : simulated(r) ? r.source || "Simulated" : "Real";
  const rows = [["Score", r.most ? `${r.points} of ${r.most}` : ""], ["Gates passed", wrong(r) && way?.passed != null ? way.passed : ""], ["Closest to a pipe", real(r.closest_m) ? `${fix(100 * r.closest_m, 0)} cm` : ""], ["Top speed", real(r.top_mps) ? `${fix(r.top_mps, 1)} m/s` : ""], ["Lowest battery", real(r.least_volts) ? `${fix(r.least_volts, 2)} V` : ""]];
  return `<section class="about told-of"><div class="scroll"><p class="q cut">${esc(`${kind}, ${when(r)}`)}</p><h3 class="big">${esc(box ? r.file : shortly(r.track))}</h3><div class="fate ${hue}">${big(says)}<span class="cut">${esc(wrong(r) ? where(r) : by(r))}</span></div>${why ? `<p class="why-so">${esc(why)}</p>` : time("Three laps", r.best_s, "blue")}${time("Best human", record, "lilac")}${time("My best here", mine, "cyan")}${box ? "" : `<div class="dark speeds"><div class="between"><span>Speed</span><span>${way ? `${fix(way.seconds, 1)} s` : ""}</span></div>${way ? speeds(way) : `<svg viewBox="0 0 ${SPEED.wide} ${SPEED.high}"></svg>`}</div>`}${way ? lapped(way) : ""}<div class="rows">${facts(rows)}</div></div><div class="acts">${button(r.key === key ? "Keep it" : "Open it", ` data-opens="${esc(r.key)}"`, {look: "main", sign: "Enter"})}${box ? "" : button(two === r.key ? "Don't compare" : two ? "Compare the two" : "Compare", ` data-holds="${esc(r.key)}"`, {sign: "x"})}</div></section>`;
}

// ---- All of it. `model` is {runs, all (those that are left, in their order), tracks, ways, shown, flat
// (all flights of a place, without its steps), key, against, mark, two, shortly, when}, `orders` what they
// can be put in order by, `empty` what is said where none is left, and `means` what the typed letters may mean.

function flights(model, {empty, sifts}) {
  const {runs, all, mark} = model, {best} = standing(runs.filter(r => r.track !== LAST)), newest = runs.reduce((a, b) => a && a.at >= b.at ? a : b, null)?.key, marked = all.find(r => r.key === mark);
  let turn = 0;
  const some = all.map(r => card(r, wrong(r) ? "dark" : COLOURS[turn++ % COLOURS.length], {...model, best, newest}));
  return {
    body: `<div class="deck"><div class="posters" data-list="flights ${esc(words(model.shown.only, "track").join(", "))}">${some.join("") || empty}</div>${marked ? about(marked, model) : ""}</div>`,
    foot: `<b data-rest data-own></b>${keys([["h j k l", "move"], ["Enter", "open"], ["x", "mark two to compare"], ...sifts ? [["b", "back"]] : []])}`,
  };
}
export function cards(model, {orders, empty, means}) {
  const {runs, all, shown, tracks: known, shortly, flat} = model, on = tabbed(shown.only), at = all.length ? step(shown, flat) : "flights", before = back(shown, flat, known);
  const here = runs.filter(r => meets(r, PLACES, shown.only)), count = word => word ? here.filter(r => FILTERS.some(f => `${f.id}=${f.of(r)}` === word)).length : here.length;
  const sifts = Boolean(anywhere(shown.only) || shown.within || shown.find), name = shown.find ? "" : titled(shown, flat, shortly);
  const title = all.length && name && (at !== "flights" || words(shown.only, "track").length === 1) ? name : sifts || !flat ? `${all.length} found` : `${all.length} flight${all.length === 1 ? "" : "s"}`;
  const {body, foot} = at === "seasons" ? seasons(model, {mark: model.mark, sifts, went: words(shown.only, "went").length}) : at === "tracks" ? tracks(model, {mark: model.mark, sifts}) : flights(model, {empty, sifts: before});
  const up = before && `<button class="up" data-up title="Back: b">${icon("back", "small")}<span>${esc(titled(before, before.flat, shortly) || "Back")}</span><kbd>b</kbd></button>`;
  const flatly = at === "flights" ? "" : `<button class="link" data-flat title="All flights: a">${all.length === 1 ? "1 flight" : `All ${all.length} flights`}</button>`;
  return `<header>${up || ""}<h2 class="big">${esc(title)}</h2><div class="seg" role="group" aria-label="Which flights">${TABS.map(([word, name]) => `<button data-tab-of="${word}" aria-pressed="${word === on}">${name} <i>${count(word)}</i></button>`).join("")}</div><button class="btn small" data-wide="1">Map and table</button>${field("p-find", "Find a flight", shown.find)}<button class="shut" data-shut aria-label="Close"><kbd>Esc</kbd></button>${means ? `<div class="means">${means}</div>` : ""}</header>`
    + `${pickers(model, orders)}${body}<div class="deck-foot">${flatly}${foot}</div>`;
}
