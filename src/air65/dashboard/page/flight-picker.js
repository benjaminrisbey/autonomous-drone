// Where a flight is chosen: all of them as cards, over the whole page, as Fly has its tracks. It sifts
// with the same words as the list beside the flight, which flight-list.js keeps. What it says is made in
// flight-cards.js; here is what the pointer and the keys do in it, and how the cards get their pictures.

import {dialog, toast} from "./dialogs.js";
import {cards, limited, picture, tabbed, turned, TABS} from "./flight-cards.js";
import {picked} from "./sieve.js";

const RESTS_MS = 110;  // the pointer marks a card once it has rested there, not on its way across others
const G_MS = 1500;  // for so long a G waits for the second, as in keys.js

// `model()` says all that cards() is to know but what is known here, `set` changes what is shown, `open`
// opens a flight and `compare` two against each other. `texts()` are what cards() takes beside the model.
export function picking({model, texts, set, open, compare}) {
  const box = dialog("f-tracks", "Flights"), ways = new Map();  // of each flight, or null where there is none
  let mark = "", two = "", resting = 0, asking = null, after = -Infinity;
  box.setAttribute("data-moves", "");  // for keys.js

  const now = () => { const known = model(); if (!known.all.some(r => r.key === mark)) mark = known.all[0]?.key || ""; return {...known, ways, mark, two}; };
  const list = () => box.querySelector(".posters");
  function draw() {
    if (!box.open) return;
    box.draw(cards(now(), texts()));
    if (!box.contains(document.activeElement)) node()?.focus({preventScroll: true});  // the card that had the keyboard has gone
    seen();
  }

  // ---- The pictures. Only the cards in sight get theirs, one after the other, for each has to be worked
  // out the first time.

  function seen() {
    const all = list(), frame = all.getBoundingClientRect(), {tracks, all: runs} = model(), missing = [];
    let below = 0;
    for (const card of all.querySelectorAll("[data-fly]")) {
      const r = card.getBoundingClientRect(), {fly} = card.dataset, place = card.querySelector(".way"), told = ways.get(fly);
      if (r.top > frame.bottom - r.height / 2) below++;
      if (r.bottom < frame.top - r.height || r.top > frame.bottom + r.height) continue;
      const run = runs.find(one => one.key === fly), is = `${fly} ${Boolean(told)}`;
      if (place.is !== is) { place.is = is; place.innerHTML = picture(run, tracks[run.track], told); }
      if (!ways.has(fly) && run.kind !== "blackbox") missing.push(run);
    }
    const more = box.querySelector("[data-rest]"), says = below ? `${below} more` : "";
    if (more.textContent !== says) more.textContent = says;
    const next = missing.find(r => r.key === mark) || missing[0];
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
    if (key === mark) draw(); else if (box.open) seen();
  }
  box.addEventListener("scroll", event => { if (event.target === list()) seen(); }, {capture: true, passive: true});
  box.addEventListener("close", () => { clearTimeout(resting); asking?.abort(); two = ""; });
  addEventListener("resize", () => { if (box.open) seen(); });

  // ----

  const node = () => box.querySelector("[data-marked]");
  function marks(key, moves = false) {
    mark = key;
    draw();
    if (!moves) return;
    node()?.scrollIntoView({block: "nearest"});
    if (!document.activeElement.matches("input")) node()?.focus({preventScroll: true});
  }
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
    if (id === "by") set({by: said});
    else if (id === "days" || id === "numbers") set({within: limited(within, id, said)});
    else set({only: picked(only, id, said)});
  }

  box.addEventListener("click", event => {
    const at = name => event.target.closest(`[data-${name}]`)?.dataset[name.replace(/-(.)/g, (_, c) => c.toUpperCase())];
    if (at("fly")) opens(at("fly"));
    else if (at("opens")) opens(at("opens"));
    else if (at("holds")) holds(at("holds"));
    else if (at("tab-of") != null) tab(at("tab-of"));
    else if (at("wide")) box.close();  // the list opens it
  });
  box.addEventListener("change", ({target}) => { if (target.dataset.pick) { target.blur(); picks(target.dataset.pick, target.value); } });
  box.addEventListener("pointerover", event => {
    clearTimeout(resting);
    const key = event.pointerType === "mouse" && event.target.closest("[data-fly]")?.dataset.fly;
    if (key && key !== mark) resting = setTimeout(() => marks(key), RESTS_MS);
  });
  // The keys go along the cards as they lie, and in the field the arrows do.
  box.addEventListener("keydown", event => {
    const {key, target} = event, typing = target.matches("input"), {all, shown} = model(), i = all.findIndex(r => r.key === mark);
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || target.matches("select") || box.querySelector(".choices:not([hidden])")) return;
    const taken = () => { event.preventDefault(); event.stopPropagation(); };
    if (key === "Enter") {
      if (!typing && target.matches("button:not([data-fly])")) return;  // which is pressed by it
      taken();
      return opens(mark);
    }
    const again = performance.now() - after < G_MS;
    after = -Infinity;
    const across = Math.max(1, getComputedStyle(list()).gridTemplateColumns.split(" ").length);
    const by = {ArrowDown: across, ArrowUp: -across, ...!typing && {ArrowRight: 1, ArrowLeft: -1, l: 1, h: -1, j: across, k: -across, G: Infinity, Home: -Infinity, End: Infinity, ...again && {g: -Infinity}}}[key];
    if (by) { taken(); const to = all[Math.max(0, Math.min(all.length - 1, i + by))]; if (to) marks(to.key, true); }
    else if (typing) return;
    else if (key === "g") { taken(); after = performance.now(); }
    else if (key === "x") { taken(); holds(mark); }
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
      mark = model().key;
      box.showModal();
      draw();
      node()?.scrollIntoView({block: "nearest"});
      node()?.focus({preventScroll: true});
    },
  };
}
