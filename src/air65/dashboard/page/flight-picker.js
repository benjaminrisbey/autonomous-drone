// Where a flight is chosen from cards, over the whole page, as Fly has its tracks: first a season, then
// one of its tracks, then the flight, or straight there by the drop-downs and the search. The same
// flights can be had as a table, which has no steps and is put in order by its headings. It sifts
// with the same words as the list beside the flight, which flight-list.js keeps. What it says is made in
// flight-cards.js and season-cards.js; here is what the pointer and the keys do in it, and how the cards get their pictures.

import {dialog, toast} from "./dialogs.js";
import {cards, limited, picture, tabbed, turned, TABS} from "./flight-cards.js";
import {icon} from "./icons.js";
import {anywhere, back, drawn, marked, placed, somewhere, step, words} from "./season-cards.js";
import {picked} from "./sieve.js";

const RESTS_MS = 110;  // the pointer marks a card once it has rested there, not on its way across others
const MOST = .6;  // of a card
const LINE_PX = 32;  // of a wheel that tells lines instead of pixels, as Firefox has it
const G_MS = 1500;  // for so long a G waits for the second, as in keys.js
const KEPT = "flights as";  // under this the browser keeps which of the two ways they were last seen in
// Whether nothing beside the flights tells of the marked one, as in flying.css. Asked when it is needed:
// this file is also read where there is no window.
const alone = () => matchMedia("(max-width:699px)").matches;

// `model()` says all that cards() is to know but what is known here, `set` changes what is shown, `open`
// opens a flight and `compare` two against each other. `texts()` are what cards() takes beside the model.
export function picking({model, texts, set, open, compare}) {
  const box = dialog("f-tracks", "Flights"), ways = new Map();  // of each flight, or null where there is none
  const marks = {seasons: "", tracks: "", flights: ""};  // at each step: a season, a track's title, a flight's key
  // `flat` is whether all flights of a place are shown without its steps, and `came` the place that the
  // list beside the flight was sifted by when this opened. It is again once this shuts, for the way
  // through the cards is not to leave that list with one track alone.
  let two = "", flat = false, came = null, resting = 0, asking = null, after = -Infinity;
  let table = false;  // whether they are a table, which has all flights that are left and no steps
  try { table = localStorage.getItem(KEPT) === "table"; } catch { /* then they are cards */ }
  box.setAttribute("data-moves", "");  // for keys.js

  const at_step = () => table ? "flights" : step(model().shown, flat);
  // What there is to mark, and all that cards() is to know. The mark stays on one that is there.
  function now() {
    const known = model(), at = at_step(), all = marked(known, at);
    if (!all.includes(marks[at])) { const playing = known.runs.find(r => r.key === known.key), its = {seasons: playing?.season, tracks: playing?.track, flights: known.key}[at]; marks[at] = all.includes(its) ? its : all[0] || ""; }
    return {...known, ways, two, flat, table, at, items: all, mark: marks[at]};
  }
  const list = () => box.querySelector("[data-list]");
  function draw() {
    if (!box.open) return;
    box.draw(cards(now(), texts()));
    if (!box.contains(document.activeElement)) node()?.focus({preventScroll: true});  // the card that had the keyboard has gone
    seen();
  }

  // ---- The pictures: of a track its pipes, of a flight its laps. Of the flights only the cards in sight
  // get theirs, one after the other, for each has to be worked out the first time. A table has none, and
  // asks only for the way of the marked one, of which the card beside it tells.

  function put(place, is, picture) { if (place.is !== is) { place.is = is; place.innerHTML = picture(); } }
  function seen() {
    const all = list(), frame = all.getBoundingClientRect(), {tracks, all: runs} = model(), missing = [];
    if (table) {
      const run = runs.find(r => r.key === marks.flights);
      if (run && run.kind !== "blackbox" && !ways.has(run.key) && !asking) ask(run);
      return;
    }
    for (const of of all.querySelectorAll("[data-mini],[data-place^='track=']")) { const title = of.dataset.mini ?? of.dataset.place.slice(6); put(of.querySelector(".way"), title, () => drawn(tracks[title]) || icon("file")); }
    let below = 0;
    for (const card of all.querySelectorAll("[data-fly]")) {
      const r = card.getBoundingClientRect(), {fly} = card.dataset, place = card.querySelector(".way"), told = ways.get(fly);
      if (r.top > frame.bottom - r.height / 2) below++;
      if (r.bottom < frame.top - r.height || r.top > frame.bottom + r.height) continue;
      const run = runs.find(one => one.key === fly);
      put(place, `${fly} ${Boolean(told)}`, () => picture(run, tracks[run.track], told));
      if (!ways.has(fly) && run.kind !== "blackbox") missing.push([r.bottom <= frame.top || r.top >= frame.bottom, run]);
    }
    const more = box.querySelector("[data-rest]"), says = below ? `${below} more` : "";
    if (more && more.textContent !== says) more.textContent = says;
    const [, next] = missing.find(([, run]) => run.key === marks.flights) || missing.find(([outside]) => !outside) || missing[0] || [];
    if (next && !asking) ask(next);
  }
  async function ask({key, at}) {
    asking = new AbortController();
    try {
      const answer = await fetch(`/flights/way?run=${encodeURIComponent(key)}&at=${at}`, {signal: asking.signal});
      ways.set(key, answer.ok ? await answer.json() : null);
    } catch (error) {
      if (error.name !== "AbortError") ways.set(key, null);  // the card has its pipes at least
    }
    asking = null;
    if (key === marks.flights) draw(); else if (box.open) seen();
  }
  box.addEventListener("scroll", event => { if (event.target === list()) seen(); }, {capture: true, passive: true});
  box.addEventListener("close", () => {
    clearTimeout(resting); asking?.abort(); two = "";
    const {only} = model().shown, before = came == null ? only : [anywhere(only), came].filter(Boolean).join("~");
    if (only !== before) set({only: before});
  });
  addEventListener("resize", () => { if (box.open) seen(); });

  // ----

  const node = () => box.querySelector("[data-marked]");
  // Where cards have just come, those before the marked one stay in sight as long as most of it is.
  function shows(come = true) {
    const card = node()?.getBoundingClientRect(), frame = list().getBoundingClientRect();
    if (card && !(come && card.top + card.height * MOST <= frame.bottom && card.left + card.width * MOST <= frame.right)) node().scrollIntoView({block: "nearest", inline: "nearest"});
    if (!document.activeElement.matches("input")) node()?.focus({preventScroll: true});
  }
  function marking(id, moves = false) {
    marks[at_step()] = id;
    draw();
    if (moves) shows(false);
  }
  // Goes to a place: "season=6", "track=RaceGOW 6, Track 1", or "" for all seasons.
  function goes(to, find = "") {
    const {shown, tracks, key} = model();
    flat = false;
    marks.flights = key;
    set({only: placed(shown.only, to, tracks), find});
    shows();
  }
  function returns() {
    const {shown, tracks} = model(), to = !table && back(shown, flat, tracks), [season, track] = [words(shown.only, "season")[0], words(shown.only, "track")[0]];
    if (!to) return;
    Object.assign(marks, season && {seasons: season}, track && {tracks: track});  // the card that it came from
    ({flat} = to);
    set({only: to.only, find: to.find});
    shows();
  }
  function flatly() { flat = true; draw(); shows(); }
  // As cards or as a table, which the browser keeps for the next time.
  function turns(on) {
    if (on === table) return;
    table = on;
    try { localStorage.setItem(KEPT, on ? "table" : "cards"); } catch { /* the next time they are cards */ }
    draw();
    shows();
  }
  // A press on a line of the table marks it, and one more opens it, as in the table of Runs. Where
  // nothing tells of the marked one, the first press opens it.
  function lines(key) { if (key === marks.flights || alone()) opens(key); else marking(key); }
  function enters(id) { const at = at_step(); if (at === "flights") opens(id); else if (id) goes(`${at === "seasons" ? "season" : "track"}=${id}`); }
  function opens(key) {
    if (!key) return;
    box.close();
    if (key !== model().key) open(key);
  }
  // The first one is kept until there is another of its track to hold it against.
  function holds(key) {
    const {runs} = model(), one = runs.find(r => r.key === two), other = runs.find(r => r.key === key);
    if (!other || other.kind === "blackbox") return;
    if (!one || one === other) { two = one ? "" : key; draw(); }
    else if (one.track !== other.track) toast("They are of two tracks", "warn");
    else { box.close(); compare(one.key, other.key); }
  }
  function tab(word) { set({only: turned(model().shown.only, word)}); }
  function picks(id, said) {
    const {only, within} = model().shown;
    if (said === "+") return;
    if (id === "by") { flat ||= at_step() !== "flights"; set({by: said}); }  // an order is one of flights
    else if (id === "track") goes(said, model().shown.find);
    else if (id === "days" || id === "numbers") set({within: limited(within, id, said)});
    else set({only: picked(only, id, said)});
  }

  box.addEventListener("click", event => {
    const at = name => event.target.closest(`[data-${name}]`)?.dataset[name.replace(/-(.)/g, (_, c) => c.toUpperCase())];
    if (at("fly")) opens(at("fly"));
    else if (at("place")) goes(at("place"));
    else if (at("to")) { const [, id] = at("to").split("="); if (now().items.includes(id)) marking(id, true); box.querySelector(`.season[data-place="${at("to")}"]`).scrollIntoView({inline: "center", block: "nearest"}); }
    else if (at("up") != null) returns();
    else if (at("flat") != null) flatly();
    else if (at("anew") != null) { flat = false; came = ""; }  // the list shows all then
    else if (at("opens")) opens(at("opens"));
    else if (at("holds")) holds(at("holds"));
    else if (at("tab-of") != null) tab(at("tab-of"));
    else if (at("line")) lines(at("line"));
    else if (at("as") != null) turns(Boolean(at("as")));
  });
  // The line that the keyboard has come to is the marked one.
  box.addEventListener("focusin", ({target}) => { const {line} = target.dataset; if (line && line !== marks.flights && target.matches(":focus-visible")) marking(line); });
  box.addEventListener("change", ({target}) => { if (target.dataset.pick) { target.blur(); picks(target.dataset.pick, target.value); } });
  // The card that the pointer was moved onto. One that only lies under a pointer at rest, where the
  // dialog opened or after the cards were scrolled, is not marked by that.
  let under = null;
  box.addEventListener("pointermove", event => {
    const card = event.pointerType === "mouse" && event.target.closest(".poster:enabled") || null;
    if (card === under) return;
    under = card;
    clearTimeout(resting);
    const {fly, place: at = ""} = card?.dataset || {}, id = fly || at.slice(at.indexOf("=") + 1);
    if (id && id !== marks[at_step()]) resting = setTimeout(() => { if (card.isConnected) marking(id); }, RESTS_MS);
  });
  // A wheel goes along the seasons, which lie side by side.
  box.addEventListener("wheel", event => {
    const strip = event.target.closest(".strip");
    if (!strip || event.ctrlKey || Math.abs(event.deltaX) >= Math.abs(event.deltaY)) return;
    event.preventDefault();
    strip.scrollLeft += event.deltaY * (event.deltaMode ? LINE_PX : 1);
  }, {passive: false});
  // The keys go along the cards as they lie, and in the field the arrows do.
  box.addEventListener("keydown", event => {
    const {key, target} = event, typing = target.matches("input"), {items, mark, shown, at} = now(), i = items.indexOf(mark);
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || target.matches("select") || box.querySelector(".choices:not([hidden])")) return;
    const taken = () => { event.preventDefault(); event.stopPropagation(); };
    if (key === "Enter") {
      if (!typing && target.matches("button:not(.poster,.whole)")) return;  // which is pressed by it
      taken();
      return enters(mark);
    }
    const again = performance.now() - after < G_MS;
    after = -Infinity;
    const across = table || at === "seasons" ? 1 : Math.max(1, getComputedStyle(list()).gridTemplateColumns.split(" ").length);
    const by = {ArrowDown: across, ArrowUp: -across, ...!typing && {...!table && {ArrowRight: 1, ArrowLeft: -1, l: 1, h: -1}, j: across, k: -across, G: Infinity, Home: -Infinity, End: Infinity, ...again && {g: -Infinity}}}[key];
    if (by) { taken(); const to = items[Math.max(0, Math.min(items.length - 1, i + by))]; if (to) marking(to, true); }
    else if (typing) return;
    else if (key === "g") { taken(); after = performance.now(); }
    else if (key === "b" || key === "Backspace") { taken(); returns(); }
    else if (key === "a") { taken(); if (at !== "flights") flatly(); }
    else if (key === "x") { taken(); if (at === "flights") holds(mark); }
    else if (key === "v") { taken(); turns(!table); }
    else if (key === "f" || key === "/") { taken(); box.querySelector("#p-find").select(); }
    else if (key === "[" || key === "]") {
      const words = TABS.map(([word]) => word), to = words[Math.max(0, words.indexOf(tabbed(shown.only))) + (key === "]" ? 1 : -1)];
      taken();
      if (to != null) tab(to);
    }
  });

  return {
    box, draw,
    show() {
      if (box.open) return;
      flat = false;
      came = somewhere(model().shown.only);
      Object.assign(marks, {seasons: "", tracks: "", flights: ""});  // so that each is on the flight that is open
      box.showModal();
      draw();
      shows();
    },
  };
}
