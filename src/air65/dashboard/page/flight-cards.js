// The flights to choose from, as text: as cards, each with who flew it, how long its three laps took and
// each of them against the best human's, or as a table with a line for each. Beside either stands all
// that there is to say of the one that is marked. The steps before the cards, seasons and tracks, are in
// season-cards.js. What sifts them is always in sight, over both. What a press or a key does there is in
// flight-picker.js.

import {esc, fix, real} from "./draw.js";
import {flownOn} from "./drawings.js";
import {ENDS, FILTERS, LAST, by, ended, found, named, simulated, wrong} from "./finding.js";
import {human} from "./fly-parts.js";
import {icon} from "./icons.js";
import {standing} from "./order.js";
import {bar, big, button, chip, closes, field, flag, keys} from "./plates.js";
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
// `clears` is whether something is chosen that "Show all" would take back.
function pickers(model, orders, clears) {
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
  return `<div class="six">${places(model, left)}${said("pilot", "Pilot", "Any pilot", "pink")}${said("end", "How it ended", "Any way", "orange")}${within("days", "When", "Any day", "cyan", DAYS.map(([said, says]) => [`days=${said}`, says]))}${within("numbers", "Score, speed, air", "Any", "green", LIMITS)}${picker("by", "Order", "indigo", false, orders.map(([value, name]) => option(value, name, null, value === shown.by)))}${clears ? button("Show all", " data-anew", {look: "large", sign: "shut"}) : ""}</div>`;
}

// ---- The cards. Those of one track would all look alike with a drawing of it, so a card leads with
// what tells its flight from the others: who flew it, how long its three laps took, and each of them
// against a lap of the best human.

const where = r => { const at = /gate (\d+), lap (\d+)/.exec(r.reason || ""); return at ? `Gate ${at[1]}, lap ${at[2]}` : ""; };
const took = r => r.best_s ? r.best_s.toFixed(2) : r.kind === "blackbox" ? "" : r.laps ? `${r.laps} lap${r.laps === 1 ? "" : "s"}` : "no lap";
// The laps that count: of a flight with more than three, its quickest three in a row.
function three(laps) {
  const sums = laps.map((_, i) => i + LAPS <= laps.length ? laps.slice(i, i + LAPS).reduce((a, b) => a + b) : Infinity), first = laps.length > LAPS ? sums.indexOf(Math.min(...sums)) : 0;
  return {first, some: laps.slice(first, first + LAPS)};
}
// As long as a lap of the best human took on a track, in s, or 0 where none has flown it.
const pace = track => (human(track?.records) || 0) / LAPS;
// Its laps as bars that end at the same length for the same time on every card of a track, with a line
// across each where a lap of the best human ends.
function laps({laps: all}, track) {
  const {first, some} = three(all), aim = pace(track), most = Math.max(1.300 * aim, ...some);
  return `<div class="lap-bars">${some.map((s, i) => `<div><span>Lap ${first + i + 1}</span>${bar(s / most, "", aim ? aim / most : null)}<b>${s.toFixed(2)}</b></div>`).join("")}</div>`;
}
// A card's name with how many letters it has: its look sets them as large as the room beside the flags
// allows, so that a long name is whole where it can be.
const flyer = name => `<b class="big flyer" style="--n:${Math.max(4, name.length)}"><i>${esc(name)}</i></b>`;
function card(r, colour, {key, against, mark, two, shortly, when, best, newest, mixed}) {
  const box = r.kind === "blackbox", held = two === r.key || against === r.key, score = r.most ? r.points : "", ill = wrong(r);
  const flags = [!box && !simulated(r) && flag("orange", "Real"), held ? flag("lilac", "Compare") : best.has(r.key) && !ill ? flag("ink", "Best") : newest === r.key && flag("cyan", "New")].filter(Boolean).join("");
  const gap = real(r.ahead) ? `<span class="gap"><b>${fix(Math.abs(r.ahead), 2)} s ${r.ahead < 0 ? "slower" : "faster"}</b> than the best human</span>` : "";
  const result = ill ? `<b class="big hero word">${FELL[ended(r)] || "Ended"}</b><span class="gap"><b>${esc(where(r))}</b></span>`
    : r.best_s ? `<b class="big hero">${r.best_s.toFixed(2)}<small>s</small></b>${gap}`
    : box ? `<b class="big hero word">Flight ${esc(r.number)}</b><span class="gap">${esc(r.firmware || "")}</span>`
    : `<b class="big hero word">${esc(took(r))}</b><span class="gap">${r.laps ? "No three laps in a row" : ""}</span>`;
  const at_end = key === r.key ? `<i class="big chosen">Chosen</i>` : `<span class="ended${ill ? " ill" : ""}">${big(ENDS[ended(r)][0])}</span>`;
  return `<button class="poster fl ${colour}" data-fly="${esc(r.key)}"${key === r.key ? ` aria-pressed="true"` : ""}${r.key === mark ? ` data-marked aria-current="true"` : ""}><span class="between">${flyer(box ? r.file : by(r) || "Flight")}<span class="flags">${flags}</span></span><span class="flew cut">${esc(`${mixed && !box ? `${shortly(r.track)}, ` : ""}${when(r)}`)}</span><span class="result">${result}</span><span class="way" data-own></span><span class="between"><span>${score === "" ? "" : `${big(score)} score`}</span>${at_end}</span></button>`;
}
// What a card says of its laps, once the way of its flight is known: of one that fell how far it came,
// and of one that flew no three laps in a row how long it was in the air.
export const picture = (r, track, told) => {
  if (!told) return "";
  if (wrong(r)) { const all = (track?.gates || 0) * LAPS; return told.passed != null && all ? `<div class="lap-bars"><div><span>Gates</span>${bar(told.passed / all, "")}<b>${told.passed} of ${all}</b></div></div>` : ""; }
  return r.best_s && told.laps?.length ? laps(told, track) : `<div class="lap-bars"><p>${fix(told.seconds, 1)} s in the air</p></div>`;
};

// ---- The one that is marked. Of a flight that fell, the pipes of its track are drawn with the way that
// it flew, and a cross where that ended: that stands where the times of one that landed are.

// How fast it was all along, as columns of small cells, with a line where each lap begins.
function speeds({speeds: all, seconds, crossings}) {
  const {wide, high, cell} = SPEED, n = Math.floor(wide / cell), top = Math.max(FASTEST, ...all);
  const columns = Array.from({length: n}, (_, i) => { const some = all.slice(Math.floor(i * all.length / n), Math.floor((i + 1) * all.length / n) || 1); return Math.max(...some.length ? some : [all[Math.min(all.length - 1, Math.floor(i * all.length / n))]]); });
  const cells = columns.map((v, i) => Array.from({length: Math.round(v / top * high / cell)}, (_, k) => `M${i * cell} ${high - (k + 1) * cell + 1}h4v4h-4z`).join("")).join("");
  return `<svg viewBox="0 0 ${wide} ${high}" aria-hidden="true"><path d="${cells}" fill="var(--cyan)"/>${crossings.map(s => `<path d="M${(s / seconds * wide).toFixed(1)} 0V${high}" stroke="var(--lime)" stroke-width="1.500"/>`).join("")}</svg>`;
}
function about(r, model) {
  const {runs, tracks, key, two, shortly, when, ways} = model, box = r.kind === "blackbox", way = ways.get(r.key), [says, hue] = ENDS[ended(r)];
  const record = human(tracks[r.track]?.records), here = runs.filter(one => one.track === r.track && one.best_s && r.track !== LAST).map(one => one.best_s), mine = here.length ? Math.min(...here) : null, most = 1.080 * Math.max(record || 0, r.best_s || 0, mine || 0);
  const time = (name, s, colour) => s ? `<div class="time"><span>${name}</span>${big(s.toFixed(2))}${bar(s / most, colour)}</div>` : "";
  const why = wrong(r) ? large((r.reason || "").replace(/,? ?gate \d+, lap \d+/, "").replace(/^lost: /, "")) : "";
  const kind = box ? "Log file" : simulated(r) ? r.source || "Simulated" : "Real";
  const rows = [["Score", r.most ? `${r.points} of ${r.most}` : ""], ["Gates passed", wrong(r) && way?.passed != null ? way.passed : ""], ["Closest to a pipe", real(r.closest_m) ? `${fix(100 * r.closest_m, 0)} cm` : ""], ["Top speed", real(r.top_mps) ? `${fix(r.top_mps, 1)} m/s` : ""], ["Lowest battery", real(r.least_volts) ? `${fix(r.least_volts, 2)} V` : ""]];
  return `<section class="about told-of"><div class="scroll"><p class="q cut">${esc(`${kind}, ${when(r)}`)}</p><h3 class="big">${esc(box ? r.file : shortly(r.track))}</h3><div class="fate ${hue}">${big(says)}<span class="cut">${esc(wrong(r) ? where(r) : by(r))}</span></div>${why ? `<p class="why-so">${esc(why)}</p>${way && tracks[r.track]?.pipes ? `<div class="fell-at">${flownOn(tracks[r.track], way.way, true)}</div>` : ""}` : time("Three laps", r.best_s, "blue") + time("Best human", record, "lilac") + time("My best here", mine, "cyan")}${box ? "" : `<div class="dark speeds"><div class="between"><span>Speed</span><span>${way ? `${fix(way.seconds, 1)} s` : ""}</span></div>${way ? speeds(way) : `<svg viewBox="0 0 ${SPEED.wide} ${SPEED.high}"></svg>`}</div>`}${way?.laps?.length ? laps(way, tracks[r.track]) : ""}<div class="rows">${facts(rows)}</div></div><div class="acts">${button(r.key === key ? "Keep it" : "Open it", ` data-opens="${esc(r.key)}"`, {look: "main", sign: "Enter"})}${box ? "" : button(two === r.key ? "Don't compare" : two ? "Compare the two" : "Compare", ` data-holds="${esc(r.key)}"`, {sign: "x"})}</div></section>`;
}

// ---- All of it. `model` is {runs, all (those that are left, in their order), tracks, ways, shown, flat
// (all flights of a place, without its steps), table (whether they are a table, which has no steps
// either), key, against, mark, two, shortly, when}, `orders` what they can be put in order by, `empty`
// what is said where none is left, and `means` what the typed letters may mean.

function flights(model, {empty, sifts, also}) {
  const {runs, all, mark, tracks} = model, {best} = standing(runs.filter(r => r.track !== LAST)), newest = runs.reduce((a, b) => a && a.at >= b.at ? a : b, null)?.key, marked = all.find(r => r.key === mark);
  // Flights of several tracks each say which is theirs. And the line across the bars is said once, under all.
  const mixed = new Set(all.filter(r => r.kind !== "blackbox").map(r => r.track)).size > 1, lined = all.some(r => r.best_s && pace(tracks[r.track]));
  let turn = 0;
  const some = all.map(r => card(r, wrong(r) ? "dark" : COLOURS[turn++ % COLOURS.length], {...model, best, newest, mixed}));
  return {
    body: `<div class="deck of-flights"><div class="posters" data-list="flights ${esc(words(model.shown.only, "track").join(", "))}">${some.join("") || empty}</div>${marked ? about(marked, model) : ""}</div>`,
    foot: `<b data-rest data-own></b>${lined ? `<span class="lap-key"><s></s>a lap of the best human</span>` : ""}${keys([["h j k l", "move"], ["Enter", "open"], ["x", "mark two to compare"], ...sifts ? [["b", "back"]] : [], ...also])}`,
  };
}

// ---- The same flights as a table: a line for each, with what one is chosen by. A press on a heading
// puts them in its order, the best first, and one more press turns that round.

const ahead = r => real(r.ahead) ? `<span class="${r.ahead < 0 ? "bad" : "good"}">${fix(Math.abs(r.ahead), 2)} s ${r.ahead < 0 ? "slower" : "faster"}</span>` : "–";
const COLUMNS = [
  {key: "track", name: "Track"},
  {key: "pilot", name: "Pilot", says: r => `<span class="cut">${esc(by(r) || "–")}</span>`},
  {key: "date", name: "When", says: (r, when) => esc(when(r))},
  {key: "end", name: "How it ended", says: r => `${chip(ENDS[ended(r)][1])}<span class="cut${wrong(r) ? " bad" : ""}">${ENDS[ended(r)][0]}</span>`},
  {key: "score", name: "Score", figure: true, says: r => r.most ? `<b>${r.points}</b>` : "–"},
  {key: "time", name: "Three laps", figure: true, says: r => r.best_s ? r.best_s.toFixed(2) : "–"},
  {key: "human", name: "Against human", figure: true, says: ahead},
  {key: "air", name: "Closest", figure: true, says: r => real(r.closest_m) ? `${fix(100 * r.closest_m, 0)} cm` : "–"},
  {key: "top", name: "Top speed", figure: true, says: r => real(r.top_mps) ? `${fix(r.top_mps, 1)} m/s` : "–"},
];
function line(r, {key, against, mark, two, shortly, when, best, newest}) {
  const box = r.kind === "blackbox", on = r.key === mark, held = two === r.key || against === r.key;
  const flags = [key === r.key && flag("lime", "Chosen"), !box && !simulated(r) && flag("orange", "Real"), held ? flag("lilac", "Compare") : best.has(r.key) && !wrong(r) ? flag("ink", "Best") : newest === r.key && flag("cyan", "New")].filter(Boolean).join("");
  const said = [box ? r.file : r.track, by(r), r.written, large(r.reason)].filter(Boolean).join(", ");
  return `<div class="tr${on ? " on" : ""}${held ? " ticked" : ""}" data-row="${esc(r.key)}"><div class="c-name"><button class="whole cut" data-line="${esc(r.key)}" title="${esc(said)}"${on ? ` data-marked aria-current="true"` : ""}>${esc(box ? r.file : shortly(r.track))}</button>${flags}</div>${COLUMNS.slice(1).map(c => `<div class="c c-${c.key}${c.figure ? " fig" : ""}">${c.says(r, when)}</div>`).join("")}</div>`;
}
function listed(model, {empty, also}) {
  const {runs, all, shown, mark} = model, {best} = standing(runs.filter(r => r.track !== LAST)), newest = runs.reduce((a, b) => a && a.at >= b.at ? a : b, null)?.key, marked = all.find(r => r.key === mark);
  const [first, turned] = shown.by.split(" ");
  const heads = COLUMNS.map(c => `<button class="c c-${c.key}${c.figure ? " fig" : ""}" data-order="${c.key}" aria-pressed="${c.key === first}" title="${c.key === first ? "Press to turn the order round" : "In the order of this"}"><span>${c.name}</span>${icon(c.key !== first ? "sort" : turned ? "up" : "down", "small")}</button>`).join("");
  return {
    body: `<div class="deck"><div class="found-of"><div class="scroll table" data-list="flights">${all.length ? `<div class="tr hd">${heads}</div>${all.map(r => line(r, {...model, best, newest})).join("")}` : empty}</div></div>${marked ? about(marked, model) : ""}</div>`,
    foot: `<b>${all.length} of ${runs.length}</b>${keys(all.length ? [["j k", "move"], ["Enter", "open"], ["x", "mark two to compare"], ...also] : also)}`,
  };
}
export function cards(model, {orders, empty, means}) {
  const {runs, all, shown, tracks: known, shortly, table} = model, flat = model.flat || table, on = tabbed(shown.only), at = all.length ? step(shown, flat) : "flights", before = table ? null : back(shown, flat, known);
  const here = runs.filter(r => meets(r, PLACES, shown.only)), count = word => word ? here.filter(r => FILTERS.some(f => `${f.id}=${f.of(r)}` === word)).length : here.length;
  const sifts = Boolean(anywhere(shown.only) || shown.within || shown.find), name = shown.find ? "" : titled(shown, flat, shortly);
  const title = all.length && name && (at !== "flights" || words(shown.only, "track").length === 1) ? name : sifts || !flat ? `${all.length} found` : `${all.length} flight${all.length === 1 ? "" : "s"}`;
  const also = [["v", table ? "cards" : "table"]];
  const {body, foot} = table ? listed(model, {empty, also}) : at === "seasons" ? seasons(model, {mark: model.mark, sifts, went: words(shown.only, "went").length, also}) : at === "tracks" ? tracks(model, {mark: model.mark, sifts, also}) : flights(model, {empty, sifts: before, also});
  const up = before && button(`${icon("back", "small")}${esc(titled(before, before.flat, shortly) || "Back")}`, ` data-up title="Back"`, {look: "keyed", sign: "b"});
  const flatly = at === "flights" ? "" : `<button class="link" data-flat title="All flights: a">${all.length === 1 ? "1 flight" : `All ${all.length} flights`}</button>`;
  // The two ways to see them. The one that is on is filled, as the page of the site is in its menu.
  const views = `<div class="seg as" role="group" aria-label="Shown as">${[["", "Cards", "cards"], ["1", "Table", "rows"]].map(([value, says, sign]) => `<button data-as="${value}" aria-pressed="${Boolean(value) === Boolean(table)}" aria-label="As ${value ? "a table" : "cards"}" title="As ${value ? "a table" : "cards"}: v">${icon(sign, "small")}<span>${says}</span></button>`).join("")}</div>`;
  return `<header>${up || ""}<h2 class="big">${esc(title)}</h2><div class="seg" role="group" aria-label="Which flights">${TABS.map(([word, name]) => `<button data-tab-of="${word}" aria-pressed="${word === on}">${name} <i>${count(word)}</i></button>`).join("")}</div>${field("p-find", "Find a flight", shown.find)}${views}${closes()}${means ? `<div class="means">${means}</div>` : ""}</header>`
    + `${pickers(model, orders, table ? Boolean(shown.only || shown.within || shown.find) : sifts)}${body}<div class="deck-foot">${flatly}${foot}</div>`;
}
