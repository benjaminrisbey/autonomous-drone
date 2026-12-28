// The flights there are, in one list, and what of them is shown: by a few typed letters, by what a
// flight is, and in the large search also by its numbers, on a map of all of them. As cards to choose
// from they are in flight-picker.js.

import {boxed} from "./boxing.js";
import {drawing} from "./drawings.js";
import {count, esc, fix, real, scatter} from "./draw.js";
import {ENDS, EXAMPLES, FILTERS, LAST, NUMBERS, by, ended, found, meant, named, simulated} from "./finding.js";
import {picking} from "./flight-picker.js";
import {icon} from "./icons.js";
import {ordered, standing} from "./order.js";
import {show} from "./patch.js";
import {big, button, end, flag, head, keys, panel, plate, stage, stat} from "./plates.js";
import {chosen, counted, spanned, toggled} from "./sieve.js";
import {chips, choices, slid, spread, ticks} from "./sifting.js";
import {groupOf} from "./tracks.js";

const NONE = {only: "", within: "", find: ""};  // sifts nothing out
const ORDERS = [["score", "Best score"], ["score turned", "Worst score"], ["time", "Quickest"], ["time turned", "Slowest"], ["date", "Newest"], ["date turned", "Oldest"]];
const KEPT = "flights searches", TILES = 8, MOST_MEANT = 6;  // of the tracks, before the drop-down with the others, and of what letters may mean
const $ = id => document.getElementById(id);

// When a flight was: the time alone, if that was today.
export function when(r, now = new Date()) {
  const [day, time] = (r.written || "").split(", "), at = new Date(r.at * 1000);
  return at.toDateString() === now.toDateString() ? time : `${day} ${time}`;
}
const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";
const took = r => r.best_s ? r.best_s.toFixed(2) : r.kind === "blackbox" ? "" : r.laps ? `${r.laps} lap${r.laps === 1 ? "" : "s"}` : "no lap";
const failed = r => r.passed === false;

function row(r, {best, newest}, {on, against}, name) {
  const box = r.kind === "blackbox", marks = best.has(r.key) ? flag("lilac", "Best") : newest.has(r.key) ? flag("cyan", "New") : "", flown = !box && !simulated(r) ? flag("orange", "Real") : "";
  const says = failed(r) ? `${ENDS[ended(r)][0]}, ${when(r)}` : [box ? `Flight ${r.number}` : by(r), when(r)].filter(Boolean).join(", ");
  return `<button class="run${on ? " on" : against ? " against" : ""}${failed(r) ? " failed" : ""}" data-run="${esc(r.key)}"${on ? ` aria-current="true"` : ""} title="${esc([box ? r.file : r.track, by(r), r.written, large(r.reason)].filter(Boolean).join(", "))}">${box ? `<span class="pic">${icon("file")}</span>` : drawing(r.track)}`
    + `<span class="what"><span class="name"><b class="big cut">${esc(box ? r.file : name)}</b>${flown || marks}</span><span class="cut says-of">${esc(says)}</span></span><span class="points">${big(r.most ? r.points : "–")}<span>${took(r)}</span></span></button>`;
}

// Called once. `chosen()` tells of the flight that is open and of the one it is compared with, `open`
// opens one, and `compare` two against each other. `widened(on)` is told whether the large search is open.
export function listing({playing, open, compare, widened}) {
  const shown = {...NONE, by: "score", wide: false, row: "", two: [], across: "top", up: "air"};
  let runs = [], tracks = {}, drawnAt = "", at = 0, typing = "";  // tracks: what is known of them, by their titles; typing: in which field, by its id

  const shortly = track => tracks[track]?.short || track;
  const names = () => named(runs, shortly);
  const sorted = some => { const [what, turned] = shown.by.split(" "); return ordered(some, what, Boolean(turned)); };
  const some = () => sorted(found(runs, shown, shortly));
  const sifts = () => Boolean(shown.only || shown.within || shown.find);

  // ---- What was typed, and what it may mean.

  const said = () => typing ? meant(shown.find, shown, names()) : [];
  const has = words => found(runs, {...NONE, ...words}, shortly).length;
  const many = picks => found(runs, {...shown, ...picks}, shortly).length;
  const lines = fits => fits.map(({says, of, colour, picks}, i) => `<button class="hint ${colour}" data-hint="${i}" aria-selected="${i === at}"><i></i><b class="cut">${esc(says)}</b><span>${of}</span>${big(many(picks))}</button>`).join("");
  function hints() {
    const letters = shown.find, fits = said().slice(0, MOST_MEANT);
    const press = [["Real", "flown=real", "violet"], ["Touched a pipe", "end=pipe", "red"], ["Lost its way", "end=lost", "orange"]].map(([says, only, colour]) => [says, {only}, colour]);
    const quick = [["Newest", {order: "date"}, "cyan"], ["Today", {within: "days=:0"}, "green"], ...press, ["All of them", {}, "lilac"]].map(([says, {order = "", ...picks}, colour]) => `<button class="${colour}" data-quick="${esc(JSON.stringify({...NONE, ...picks, ...order && {by: order}}))}"><i></i><b>${says}</b><span>${order ? runs.length : has(picks)}</span></button>`).join("");
    return `${letters ? `<h3>${fits.length ? `Starting with “${esc(letters)}”` : `Flights with “${esc(letters)}” in them`}</h3>${lines(fits)}` : ""}<h3>One press</h3><div class="quick">${quick}</div><h3>You can also type</h3><div class="examples">${EXAMPLES.map(says => `<button data-type="${says}">${says}</button>`).join("")}</div>${button("All filters", ` data-wide="1"`, {look: "main"})}`;
  }

  // ---- The list.

  const seeks = () => `<label class="field${shown.wide ? " large" : ""}">${icon("search", shown.wide ? "" : "small")}${chips(shown.only, shown.within, names(), NUMBERS)}<input type="search" id="f-find" placeholder="${sifts() ? "" : "Find a flight"}" aria-label="Find a flight" autocomplete="off" spellcheck="false" value="${esc(shown.find)}">${sifts() ? "" : "<kbd>f</kbd>"}</label>`;
  const order = () => `<select id="f-by" aria-label="Order">${ORDERS.map(([value, name]) => `<option value="${value}"${value === shown.by ? " selected" : ""}>${name}</option>`).join("")}</select>`;
  function small() {
    const all = some(), {key, against} = playing(), marks = standing(runs.filter(r => r.track !== LAST));
    const rows = all.map(r => row(r, marks, {on: r.key === key, against: r.key === against}, shortly(r.track))).join("");
    return `${head("Flights", "indigo", runs.length ? sifts() ? `<button class="link" data-anew>Show all</button><span>${all.length} of ${runs.length}</span>` : runs.length : "")}<div class="finds">${seeks()}<button class="btn main only small" data-cards aria-haspopup="dialog" aria-label="Pick from cards" title="Pick from cards: c">${icon("cards", "small")}</button></div>
<div class="finds">${order()}<button class="btn small" id="open">${icon("plus", "small")}Open a file</button></div><div class="scroll" id="flights">${rows || (runs.length ? nothing() : "")}</div><div class="foot s"><span>${all.length ? `${all.length} flight${all.length === 1 ? "" : "s"}` : ""}</span>${keys([["j k", "move"], ["Enter", "open"]])}</div>`;
  }
  // Nothing is like all of what was asked: what there would be without each of it.
  function nothing() {
    const words = [...choices(shown.only, shown.within, names(), NUMBERS), ...shown.find ? [{id: "find", says: `“${shown.find}”`, colour: "cyan", marks: " data-forget"}] : []];
    const without = ({id, marks}) => { const word = /data-only="([^"]*)"/.exec(marks)?.[1]; return id === "find" ? {find: ""} : word ? {only: shown.only.split("~").filter(one => esc(one) !== word).join("~")} : {within: spanned(shown.within, id, null, null)}; };
    const lines = words.map(one => ({...one, n: found(runs, {...shown, ...without(one)}, shortly).length})).sort((a, b) => b.n - a.n);
    return `<div class="no-flight"><div class="dark">${big("No flight")}<span>${words.length > 1 ? `has all ${words.length === 2 ? "two" : words.length === 3 ? "three" : words.length}` : "is like that"}</span></div><h3>Leave out</h3>${lines.map(({says, marks, n}, i) => `<button class="leave${i ? "" : " best"}"${marks}><b class="cut">${esc(says)}</b>${big(n)}</button>`).join("")}${button(`Show all ${count(runs.length)}`, " data-anew", {sign: "shut"})}</div>`;
  }

  // ---- The large search.

  const marked = all => all.find(r => r.key === shown.row) || all.find(r => r.key === playing().key) || all[0];
  function filters() {
    const all = names(), list = FILTERS.filter(({id}) => id !== "track" && id !== "went");
    return `${head("Filters", "indigo", sifts() ? `<button class="link" data-anew>Show all</button>` : "")}<div class="scroll">${list.map(filter => ticks(filter, found(runs, {...shown, only: ""}, shortly), FILTERS, shown.only, all[filter.id])).join("")}</div>`;
  }
  const colour = r => `var(--${ENDS[ended(r)][1]})`;
  const mapped = () => {
    const [x, y] = [shown.across, shown.up].map(id => NUMBERS.find(n => n.id === id)), left = new Set(some().map(r => r.key)), on = marked(some())?.key;
    const dots = runs.filter(r => real(x.of(r)) && real(y.of(r))).map(r => ({key: r.key, x: x.of(r), y: y.of(r), colour: left.has(r.key) ? colour(r) : "#4A4A48", ring: r.key === on, name: ""}));
    return {dots: dots.sort((a, b) => left.has(a.key) - left.has(b.key)), xName: x.axis, yName: y.axis};
  };
  function map() {
    const pick = (what, says) => `<label><span>${says}</span><select data-axis="${what}" aria-label="${what === "up" ? "Upwards" : "Across"}">${NUMBERS.map(n => `<option value="${n.id}"${n.id === shown[what] ? " selected" : ""}>${n.axis}</option>`).join("")}</select></label>`;
    const size = sizes.map || {w: 540, h: 250}, there = new Set(some().map(ended));
    return stage("map", "Map", "cyan", "", `${pick("across", "across")}${pick("up", "up")}`, `<div class="fit" data-fit="map" data-box>${scatter({...size, ...mapped()})}</div><div class="key s">${Object.entries(ENDS).filter(([id]) => there.has(id)).map(([, [name, hue]]) => `<span><i class="chip ${hue}"></i>${name}</span>`).join("")}</div>`);
  }
  function preview(r, all) {
    if (!r) return "";
    const {key} = playing(), facts = [["Score", r.most ? r.points : "–", ""], ["Laps", r.best_s ? r.best_s.toFixed(2) : r.laps ?? "–", r.best_s ? "s" : ""], ["Closest", real(r.closest_m) ? fix(100 * r.closest_m, 0) : "–", "cm"], ["Speed", fix(r.top_mps, 1), "m/s"]];
    return panel("preview", "Flight", ENDS[ended(r)][1], `${all.indexOf(r) + 1} of ${all.length}`, `<div class="dark">${r.kind === "blackbox" ? icon("file") : drawing(r.track)}<b class="s">${ENDS[ended(r)][0]}</b></div><div class="in"><div class="between">${big(r.kind === "blackbox" ? r.file : shortly(r.track))}<b>${simulated(r) ? "Simulated" : "Real"}</b></div><p class="q cut">${esc([by(r), when(r)].filter(Boolean).join(", "))}</p><div class="stats">${facts.map(([name, value, unit]) => stat(name, value, unit)).join("")}</div><div class="acts">${button("Open", ` data-run="${esc(r.key)}"`, {look: "main", sign: "enter"})}${key && key !== r.key && r.kind !== "blackbox" ? button("Compare", ` data-with="${esc(r.key)}"`) : ""}</div></div>`);
  }
  const COLUMNS = [["Track", r => `<b class="cut">${esc(r.kind === "blackbox" ? r.file : shortly(r.track))}${simulated(r) ? "" : ", real"}</b>`], ["Pilot", r => `<span class="cut">${esc(by(r) || "–")}</span>`], ["When", r => esc(when(r)), "date"], ["How it ended", r => `<span class="cut${failed(r) ? " bad" : ""}">${ENDS[ended(r)][0]}</span>`], ["Three laps", r => r.best_s ? r.best_s.toFixed(2) : "–", "time"], ["Score", r => r.most ? r.points : "–", "score"], ["Closest", r => real(r.closest_m) ? `${fix(100 * r.closest_m, 0)} cm` : "–"], ["Top speed", r => real(r.top_mps) ? `${fix(r.top_mps, 1)} m/s` : "–"]];
  function table(all, on) {
    const lines = all.map(r => `<div class="tr${r === on ? " on" : ""}${shown.two.includes(r.key) ? " ticked" : ""}"><input type="checkbox" class="tick" data-tick="${esc(r.key)}" aria-label="Compare ${esc(shortly(r.track))}, ${esc(when(r))}"${shown.two.includes(r.key) ? " checked" : ""}${r.kind === "blackbox" ? " disabled" : ""}>${COLUMNS.map(([, says], i) => i ? `<div${i > 3 ? ` class="fig"` : ""}>${says(r)}</div>` : `<button class="whole" data-line="${esc(r.key)}"${r === on ? ` aria-current="true"` : ""}><i class="chip ${ENDS[ended(r)][1]}"></i>${says(r)}</button>`).join("")}</div>`).join("");
    const kept = saved(), alike = shown.two.length === 2 && new Set(shown.two.map(key => runs.find(r => r.key === key)?.track)).size === 1;
    const right = `${order()}${button("Compare the two", ` data-two${alike ? "" : " disabled"} title="${shown.two.length === 2 && !alike ? "They are of two tracks" : "Mark two of one track with x"}"`, {look: "small"})}<button class="btn small" data-save${sifts() && !kept.some(([, one]) => same(one)) ? "" : " disabled"}>Save this search</button>${kept.length ? `<select id="f-saved" aria-label="Saved searches"><option value="">Saved searches</option>${kept.map(([name], i) => `<option value="${i}">${esc(name)}</option>`).join("")}${kept.some(([, one]) => same(one)) ? `<option value="gone">Forget this one</option>` : ""}</select>` : ""}`;
    return panel("found fills", "Found", "lilac", right, `<div class="scroll table"><div class="tr hd"><span></span>${COLUMNS.map(([name, , sorts], i) => sorts ? `<button class="${i > 3 ? "fig" : ""}" data-order="${sorts}" aria-pressed="${shown.by.startsWith(sorts)}">${name}${shown.by.startsWith(sorts) ? icon(shown.by.endsWith("turned") ? "up" : "down", "small") : ""}</button>` : `<span${i > 3 ? ` class="fig"` : ""}>${name}</span>`).join("")}</div>${lines || `<div class="wide">${nothing()}</div>`}</div><div class="foot s"><span>j k moves, Enter opens, x marks two to compare</span><span>${all.length} of ${runs.length}</span></div>`);
  }
  function tiles() {
    const track = FILTERS.find(f => f.id === "track"), n = counted(found(runs, {...shown, only: ""}, shortly), FILTERS, shown.only, track), on = chosen(shown.only).filter(([id]) => id === "track").map(([, word]) => word);
    const total = Map.groupBy(runs.filter(r => r.track !== LAST), r => r.track), all = [...total].sort((a, b) => on.includes(b[0]) - on.includes(a[0]) || b[1].length - a[1].length).map(([name]) => name);
    const place = Object.keys(tracks), first = all.slice(0, TILES).sort((a, b) => place.indexOf(a) - place.indexOf(b)), others = all.slice(TILES);
    return panel("tracks-of", "Track", "lime", "press one or more", `<div class="tiles">${first.map(name => `<button data-only="track=${esc(name)}" aria-pressed="${on.includes(name)}" title="${esc(name)}"${n.get(name) ? "" : ` class="nothing"`}>${drawing(name)}${big(n.get(name) || 0)}<b class="cut">${esc(shortly(name))}</b></button>`).join("")}${others.length ? `<select data-other aria-label="Other tracks"><option value="">${others.length} more tracks</option>${others.map(name => `<option value="${esc(name)}">${esc(shortly(name))} (${n.get(name) || 0})</option>`).join("")}</select>` : ""}</div>`);
  }
  function wide() {
    const all = some(), on = marked(all), left = found(runs, shown, shortly);
    return `<div class="typing">${seeks()}${button("Close", ` data-wide=""`, {look: "main", sign: "Esc"})}</div>${tiles()}<div class="maps">${map()}${panel("numbers-of", "Numbers", "green", "drag the handles", `<div class="in">${["score", "laps", "days", "air", "top"].map(id => NUMBERS.find(n => n.id === id)).map(n => spread(n, runs, left, shown.within)).join("")}</div>`)}${preview(on, all)}</div>${table(all, on)}`;
  }

  // What the plate says meanwhile.
  function summary() {
    const all = found(runs, shown, shortly), flies = all.filter(r => !simulated(r)).length;
    return plate({word: String(all.length), colour: all.length ? "lime" : "orange", name: sifts() ? "flights found" : "flights", value: `of ${runs.length}`, says: `${flies} real, ${all.length - flies} simulated`});
  }

  // ---- The searches that were kept, in this browser.

  const same = one => one.only === shown.only && one.within === shown.within && one.find === shown.find;
  function saved() { try { return JSON.parse(localStorage.getItem(KEPT) || "[]"); } catch { return []; } }
  function save(all) { try { localStorage.setItem(KEPT, JSON.stringify(all)); } catch { /* it keeps none */ } draw(); }

  // ----

  const sizes = {};
  let sought = null;  // the flight that the list was last scrolled to
  function draw() {
    show($("list"), shown.wide ? filters() : small());
    cards.draw();
    const {key} = playing(), on = !shown.wide && key !== sought && $("flights").querySelector(".run.on");
    if (on?.offsetParent) { sought = key; on.scrollIntoView({block: "nearest"}); }
    if (shown.wide) {
      show($("state"), summary());
      show($("wide"), wide());
      const box = $("wide").querySelector("[data-fit]"), size = {w: box.clientWidth, h: box.clientHeight};
      if (size.w && (sizes.map?.w !== size.w || sizes.map?.h !== size.h)) { sizes.map = size; show($("wide"), wide()); }
    }
    const open = typing === "f-find" && !shown.wide;
    $("hints").hidden = !open;
    if (open) show($("hints"), hints());
  }
  function set(changes) { Object.assign(shown, changes); draw(); }
  function widen(on) {
    if (on === shown.wide) return;
    typing = "";
    Object.assign(shown, {wide: on, row: "", two: on ? shown.two : []});
    widened(on);
    draw();
  }
  const type = field => { typing = field; at = 0; draw(); };
  // What a typed word may mean takes its place.
  function take(i) { const one = said()[i]; if (one) { at = 0; const field = $(typing); set(one.picks); field.value = ""; field.focus(); } return Boolean(one); }

  const cards = picking({
    model: () => ({runs, all: some(), tracks, shown, shortly, when, ...playing()}), set, open, compare,
    texts: () => ({orders: ORDERS, empty: runs.length ? nothing() : "", means: typing === "p-find" ? lines(said().slice(0, MOST_MEANT)) : ""}),
  });
  const DOES = {
    only: word => { const i = word.indexOf("="); set({only: toggled(shown.only, word.slice(0, i), word.slice(i + 1))}); },
    free: id => set({within: spanned(shown.within, id, null, null)}),
    anew: () => set(NONE), forget: () => set({find: ""}),
    wide: on => widen(Boolean(on)), cards: () => cards.show(),
    line: key => key === shown.row ? open(key) : set({row: key}),
    with: key => { widen(false); compare(playing().key, key); },
    two: () => { const two = shown.two; widen(false); compare(...two); },
    order: what => set({by: shown.by === what ? `${what} turned` : what}),
    save: () => save([[choices(shown.only, shown.within, names(), NUMBERS).map(one => one.says).concat(shown.find || []).join(", "), {only: shown.only, within: shown.within, find: shown.find}], ...saved()]),
    hint: i => take(+i), type: says => { set({find: says}); $("f-find").value = says; $("f-find").focus(); },
    quick: said => { typing = ""; set(JSON.parse(said)); },
  };
  const PRESSED = Object.keys(DOES).map(name => `[data-${name}]`).join(",");
  for (const part of [$("list"), $("wide"), $("hints"), cards.box]) {
    part.addEventListener("mousedown", event => { if (event.target.closest(".hints,.means")) event.preventDefault(); });  // the field keeps the keyboard
    part.addEventListener("click", event => {
      const el = event.target.closest(PRESSED);
      if (!el || el.matches("input,select") || el.dataset.run) return;
      event.preventDefault();
      const name = Object.keys(DOES).find(name => el.dataset[name] != null);
      DOES[name](el.dataset[name]);
    });
  }
  const FIELD = "#f-find,#p-find";
  for (const part of [$("list"), $("wide"), cards.box]) {
    part.addEventListener("input", event => {
      const el = event.target;
      if (el.matches(FIELD)) { at = 0; set({find: el.value.trim()}); }
      else if (el.dataset.span) set({within: slid(el, shown.within)});
    });
    part.addEventListener("change", event => {
      const el = event.target, {only, tick, axis, other} = el.dataset;
      if (only != null) DOES.only(only);
      else if (tick != null) mark(tick);
      else if (axis) { el.blur(); set({[axis]: el.value}); }
      else if (other != null && el.value) DOES.only(`track=${el.value}`);
      else if (el.id === "f-by") { el.blur(); set({by: el.value}); }
      else if (el.id === "f-saved") { el.blur(); if (el.value === "gone") save(saved().filter(([, one]) => !same(one))); else if (el.value) set(saved()[+el.value][1]); }
    });
    part.addEventListener("focusin", event => { if (event.target.matches(FIELD)) type(event.target.id); else if (event.target.matches(".whole:focus-visible") && event.target.dataset.line !== shown.row) set({row: event.target.dataset.line}); });
    part.addEventListener("focusout", event => { if (event.target.matches(FIELD)) type(""); });
  }
  const mark = key => set({two: shown.two.includes(key) ? shown.two.filter(one => one !== key) : [...shown.two, key].slice(-2)});
  // In the field the arrows go along what the letters may mean, Enter takes it, and Backspace takes off
  // the last word. Before the keys that are alike everywhere, which would leave the field.
  addEventListener("keydown", event => {
    if (!event.target.matches?.(FIELD)) {
      if (event.key === "Escape" && shown.wide && !document.querySelector("dialog[open],.choices:not([hidden])")) widen(false);
      return;
    }
    const taken = () => { event.preventDefault(); event.stopImmediatePropagation(); }, n = Math.min(MOST_MEANT, said().length), last = choices(shown.only, shown.within, names(), NUMBERS).at(-1);
    if (event.key === "Enter" && n) { taken(); take(at); }
    else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && n) { taken(); at = Math.max(0, Math.min(n - 1, at + (event.key === "ArrowDown" ? 1 : -1))); draw(); }
    else if (event.key === "Backspace" && !event.target.value && last) { taken(); if (/data-only/.test(last.marks)) set({only: shown.only.split("~").slice(0, -1).join("~")}); else DOES.free(last.id); }
  }, true);
  boxed($("wide"), "[data-box]", {
    drawn: () => ({...mapped(), size: sizes.map}),
    chose: ({x, y}) => {
      const near = (id, [from, to]) => { const {step} = NUMBERS.find(n => n.id === id); return [Math.floor(from / step) * step, Math.ceil(to / step) * step]; };
      set({within: spanned(spanned(shown.within, shown.across, ...near(shown.across, x)), shown.up, ...near(shown.up, y))});
    },
    pressed: key => set({row: key}),
  });
  new ResizeObserver(() => { if (shown.wide) draw(); }).observe($("wide"));

  return {
    draw, mark, cards: () => cards.show(),
    get wide() { return shown.wide; },
    // Shows the flights of that pilot alone.
    of(pilot) { const word = by({pilot}); set({...NONE, only: `pilot=${word}`}); },
    take(now, known = tracks) {
      const said = JSON.stringify(now);
      if (said === drawnAt && known === tracks) return;
      [runs, tracks, drawnAt] = [now.map(r => ({...r, season: groupOf(known[r.track] || {})})), known, said];
      draw();
    },
    find: key => runs.find(r => r.key === key),
    // Those that one can be held against: the others of its track.
    like: key => { const it = runs.find(r => r.key === key); return it && it.kind !== "blackbox" ? sorted(runs.filter(r => r.track === it.track && r.key !== key && r.kind !== "blackbox")) : []; },
    get first() { return some()[0]; },
    name: shortly,
    seek() { $("f-find").focus(); $("f-find").select(); },
    rows: () => [...document.querySelectorAll(shown.wide ? "#wide .whole" : "#flights .run")].filter(node => node.offsetParent),
    above: () => ["f-by"].map($).filter(node => node?.offsetParent),
  };
}
