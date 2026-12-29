// The flights there are, in one list, and what of them is shown: by a few typed letters, by what a
// flight is and by its numbers, and in which order. As cards and as a table to choose from they are in
// flight-picker.js, which sifts with the same words.

import {drawing} from "./drawings.js";
import {count, esc} from "./draw.js";
import {ENDS, EXAMPLES, LAST, NUMBERS, by, ended, found, meant, named, simulated} from "./finding.js";
import {picking} from "./flight-picker.js";
import {human} from "./fly-parts.js";
import {icon} from "./icons.js";
import {ordered, standing} from "./order.js";
import {show} from "./patch.js";
import {big, button, flag, head, keys} from "./plates.js";
import {spanned, toggled} from "./sieve.js";
import {chips, choices} from "./sifting.js";
import {groupOf} from "./tracks.js";

const NONE = {only: "", within: "", find: ""};  // sifts nothing out
const ORDERS = [["score", "Best score"], ["score turned", "Worst score"], ["time", "Quickest"], ["time turned", "Slowest"], ["date", "Newest"], ["date turned", "Oldest"]];
// The orders that only a heading of the table gives, and what the drop-down calls each of them.
const MORE = {human: "time against human", air: "air to pipes", top: "top speed", track: "track", pilot: "pilot", end: "how it ended"};
const MOST_MEANT = 6;  // of what letters may mean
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

// Called once. `playing()` tells of the flight that is open and of the one it is compared with, `open`
// opens one, and `compare` two against each other.
export function listing({playing, open, compare}) {
  const shown = {...NONE, by: "score"};
  let runs = [], tracks = {}, drawnAt = "", at = 0, typing = "";  // tracks: what is known of them, by their titles; typing: in which field, by its id

  const shortly = track => tracks[track]?.short || track;
  const names = () => named(runs, shortly);
  const WORDS = {track: r => r.kind === "blackbox" ? r.file : shortly(r.track), pilot: by, end: r => ENDS[ended(r)][0]};  // as the table says them
  const sorted = some => { const [what, turned] = shown.by.split(" "); return ordered(some, what, Boolean(turned), WORDS[what]); };
  const orders = () => ORDERS.some(([value]) => value === shown.by) ? ORDERS : [...ORDERS, [shown.by, `By ${MORE[shown.by.split(" ")[0]]}`]];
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
    return `${letters ? `<h3>${fits.length ? `Starting with “${esc(letters)}”` : `Flights with “${esc(letters)}” in them`}</h3>${lines(fits)}` : ""}<h3>One press</h3><div class="quick">${quick}</div><h3>You can also type</h3><div class="examples">${EXAMPLES.map(says => `<button data-type="${says}">${says}</button>`).join("")}</div>${button("All filters", " data-cards", {look: "main"})}`;
  }

  // ---- The list.

  const seeks = () => `<label class="field">${icon("search", "small")}${chips(shown.only, shown.within, names(), NUMBERS)}<input type="search" id="f-find" placeholder="${sifts() ? "" : "Find a flight"}" aria-label="Find a flight" autocomplete="off" spellcheck="false" value="${esc(shown.find)}">${sifts() ? "" : "<kbd>f</kbd>"}</label>`;
  const order = () => `<select id="f-by" aria-label="Order">${orders().map(([value, name]) => `<option value="${value}"${value === shown.by ? " selected" : ""}>${name}</option>`).join("")}</select>`;
  function small() {
    const all = some(), {key, against} = playing(), marks = standing(runs.filter(r => r.track !== LAST));
    const rows = all.map(r => row(r, marks, {on: r.key === key, against: r.key === against}, shortly(r.track))).join("");
    return `${head("Flights", "indigo", runs.length ? sifts() ? `<button class="link" data-anew>Show all</button><span>${all.length} of ${runs.length}</span>` : runs.length : "")}<div class="finds">${seeks()}</div>
<div class="finds">${order()}${button("Open a file", ` id="open" data-open="file" title="A flight log of the drone, or a flight that was saved"`, {look: "small", sign: "plus"})}</div><div class="scroll" id="flights">${rows || (runs.length ? nothing() : "")}</div>${runs.length ? `<div class="all-of">${button("All flights", ` data-open="cards" title="Every flight as a card, by season and track"`, {look: "main", sign: "c"})}</div>` : ""}<div class="foot s"><span>${all.length ? `${all.length} flight${all.length === 1 ? "" : "s"}` : ""}</span>${keys([["j k", "move"], ["Enter", "open"]])}</div>`;
  }
  // Nothing is like all of what was asked: what there would be without each of it.
  function nothing() {
    const words = [...choices(shown.only, shown.within, names(), NUMBERS), ...shown.find ? [{id: "find", says: `“${shown.find}”`, colour: "cyan", marks: " data-forget"}] : []];
    const without = ({id, marks}) => { const word = /data-only="([^"]*)"/.exec(marks)?.[1]; return id === "find" ? {find: ""} : word ? {only: shown.only.split("~").filter(one => esc(one) !== word).join("~")} : {within: spanned(shown.within, id, null, null)}; };
    const lines = words.map(one => ({...one, n: found(runs, {...shown, ...without(one)}, shortly).length})).sort((a, b) => b.n - a.n);
    return `<div class="no-flight"><div class="dark">${big("No flight")}<span>${words.length > 1 ? `has all ${words.length === 2 ? "two" : words.length === 3 ? "three" : words.length}` : "is like that"}</span></div><h3>Leave out</h3>${lines.map(({says, marks, n}, i) => `<button class="leave${i ? "" : " best"}"${marks}><b class="cut">${esc(says)}</b>${big(n)}</button>`).join("")}${button(`Show all ${count(runs.length)}`, " data-anew", {sign: "shut"})}</div>`;
  }

  // ----

  let sought = null;  // the flight that the list was last scrolled to
  function draw() {
    show($("list"), small());
    cards.draw();
    const {key} = playing(), on = key !== sought && $("flights").querySelector(".run.on");
    if (on?.offsetParent) { sought = key; on.scrollIntoView({block: "nearest"}); }
    const open = typing === "f-find";
    $("hints").hidden = !open;
    if (open) show($("hints"), hints());
  }
  function set(changes) { Object.assign(shown, changes); draw(); }
  const type = field => { typing = field; at = 0; draw(); };
  // What a typed word may mean takes its place.
  function take(i) { const one = said()[i]; if (one) { at = 0; const field = $(typing); set(one.picks); field.value = ""; field.focus(); } return Boolean(one); }

  const cards = picking({
    model: () => ({runs, all: some(), tracks, shown, shortly, when, ...playing()}), set, open, compare,
    texts: () => ({orders: orders(), empty: runs.length ? nothing() : "", means: typing === "p-find" ? lines(said().slice(0, MOST_MEANT)) : ""}),
  });
  const DOES = {
    only: word => { const i = word.indexOf("="); set({only: toggled(shown.only, word.slice(0, i), word.slice(i + 1))}); },
    free: id => set({within: spanned(shown.within, id, null, null)}),
    anew: () => set(NONE), forget: () => set({find: ""}),
    cards: () => cards.show(),
    order: what => set({by: shown.by === what ? `${what} turned` : what}),
    hint: i => take(+i), type: says => { set({find: says}); $("f-find").value = says; $("f-find").focus(); },
    quick: said => { typing = ""; set(JSON.parse(said)); },
  };
  const PRESSED = Object.keys(DOES).map(name => `[data-${name}]`).join(",");
  for (const part of [$("list"), $("hints"), cards.box]) {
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
  for (const part of [$("list"), cards.box]) {
    part.addEventListener("input", event => { const el = event.target; if (el.matches(FIELD)) { at = 0; set({find: el.value.trim()}); } });
    part.addEventListener("change", event => { const el = event.target; if (el.id === "f-by") { el.blur(); set({by: el.value}); } });
    part.addEventListener("focusin", event => { if (event.target.matches(FIELD)) type(event.target.id); });
    part.addEventListener("focusout", event => { if (event.target.matches(FIELD)) type(""); });
  }
  // In the field the arrows go along what the letters may mean, Enter takes it, and Backspace takes off
  // the last word. Before the keys that are alike everywhere, which would leave the field.
  addEventListener("keydown", event => {
    if (!event.target.matches?.(FIELD)) return;
    const taken = () => { event.preventDefault(); event.stopImmediatePropagation(); }, n = Math.min(MOST_MEANT, said().length), last = choices(shown.only, shown.within, names(), NUMBERS).at(-1);
    if (event.key === "Enter" && n) { taken(); take(at); }
    else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && n) { taken(); at = Math.max(0, Math.min(n - 1, at + (event.key === "ArrowDown" ? 1 : -1))); draw(); }
    else if (event.key === "Backspace" && !event.target.value && last) { taken(); if (/data-only/.test(last.marks)) set({only: shown.only.split("~").slice(0, -1).join("~")}); else DOES.free(last.id); }
  }, true);

  return {
    draw, cards: () => cards.show(),
    // Shows the flights of that pilot alone.
    of(pilot) { const word = by({pilot}); set({...NONE, only: `pilot=${word}`}); },
    take(now, known = tracks) {
      const said = JSON.stringify(now);
      if (said === drawnAt && known === tracks) return;
      // Each is told its season, and by how many seconds its three laps were ahead of the best human there.
      const ahead = r => { const record = human(known[r.track]?.records); return record && r.best_s ? record - r.best_s : null; };
      [runs, tracks, drawnAt] = [now.map(r => ({...r, season: groupOf(known[r.track] || {}), ahead: ahead(r)})), known, said];
      draw();
    },
    find: key => runs.find(r => r.key === key),
    // Those that one can be held against: the others of its track.
    like: key => { const it = runs.find(r => r.key === key); return it && it.kind !== "blackbox" ? sorted(runs.filter(r => r.track === it.track && r.key !== key && r.kind !== "blackbox")) : []; },
    get first() { return some()[0]; },
    name: shortly,
    seek() { $("f-find").focus(); $("f-find").select(); },
    rows: () => [...document.querySelectorAll("#flights .run")].filter(node => node.offsetParent),
    above: () => ["f-by"].map($).filter(node => node?.offsetParent),
  };
}
