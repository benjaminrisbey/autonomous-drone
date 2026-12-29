// The tracks to choose from, as posters, a season at a time, or those that have the words that are looked
// for. Fly, Compare and Pilots open the same one, so that a track is chosen in one way on the whole site.

import {poster as drawn} from "./drawings.js";
import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {button, closes, field, keys} from "./plates.js";
import {groups, marked, seasonOf} from "./tracks.js";

// A track wears the colour of its place in its season, wherever it is drawn. Lime is not among them: it
// is what is chosen. Nor is black, which a flight that went wrong wears.
export const COLOURS = ["blue", "pink", "orange", "cyan", "green", "lilac"];
const LEGEND = keys([["h j k l", "move"], ["Enter", "pick"], ["[ ]", "season"], ["f", "find"]]);

// What stands in the dialog. `all` are the tracks, `chosen` the id of the one that is in use, and `at` says
// where the dialog stands: {mark, season, find}. `note(t)` is the word at a poster's top right, `figure(t)`
// what stands at its lower right, `about(t)` what is known of the marked one, as html.
export function picker({all, chosen, at, note = () => "", figure = () => "", about = () => ""}) {
  const seasons = groups(all), found = marked(all, at), it = all.find(t => t.id === at.mark) || found[0] || all.find(t => t.id === chosen);
  const name = at.find ? `${found.length} found` : seasons.find(([id]) => id === at.season)?.[1] || "Tracks";
  const colour = t => { const own = seasons.find(([, , some]) => some.includes(t))?.[2] || found; return COLOURS[Math.max(0, own.indexOf(t)) % COLOURS.length]; };
  const poster = t => {
    const on = t.id === chosen, title = t.title === t.id || !t.number ? t.title : at.find ? t.short : `Track ${t.number}`;
    return `<button class="poster ${colour(t)}" data-track="${esc(t.id)}" aria-pressed="${on}"${t.id === at.mark ? ` data-marked aria-current="true"` : ""}><em class="big">${t.number || ""}</em><span class="between"><b class="big">${esc(title)}</b><span>${note(t)}</span></span>${t.pipes && t.guide ? drawn(t) : `<svg class="pic"></svg>`}<span class="between"><span><b class="big">${t.gates ?? ""}</b>${t.gates ? " gates" : ""}</span>${on ? `<i class="big chosen">Chosen</i>` : `<b class="big">${figure(t)}</b>`}</span></button>`;
  };
  return `<header><h2 class="big">${esc(name)}</h2><div class="seg" role="group" aria-label="Season">${seasons.map(([id, says, some]) => `<button data-season="${id}" aria-pressed="${!at.find && id === at.season}">${says} <i>${some.length}</i></button>`).join("")}</div>${field("t-find", "Find a track", at.find)}${closes()}</header>`
    + `<div class="deck"><div class="posters">${found.map(poster).join("") || `<div class="empty">${icon("search")}<b>No track is like that</b></div>`}</div>${it && found.length ? `<section class="about told-of"><div class="scroll">${about(it)}</div><div class="acts">${button(it.id === chosen ? "Keep it" : "Pick it", ` data-picks="${esc(it.id)}"`, {look: "main", sign: "Enter"})}</div></section>` : ""}</div><div class="deck-foot"><b data-rest data-own></b>${LEGEND}</div>`;
}

// ---- In the browser.

// Has a dialog of dialogs.js choose among them. `known()` gives the tracks and `chosen()` the id of the one
// that is in use, `told()` is what picker() takes besides, and `picked(id)` is called with another one.
// Gives what opens it, and what draws it once more where it is open.
export function choosing(box, {known, chosen, told = () => ({}), picked}) {
  const at = {mark: "", season: "", find: ""};
  // How many posters lie under what is in sight, said at the foot as Flights' picker says it: a season
  // can have more tracks than a window has room for.
  function rest() {
    const all = box.querySelector(".posters"), says = box.querySelector("[data-rest]");
    if (!all || !says) return;
    const frame = all.getBoundingClientRect(), under = one => { const r = one.getBoundingClientRect(); return r.top > frame.bottom - r.height / 2; };
    const below = [...all.querySelectorAll("[data-track]")].filter(under).length, more = below ? `${below} more` : "";
    if (says.textContent !== more) says.textContent = more;
  }
  const draw = () => {
    box.draw(picker({all: known(), chosen: chosen(), at, ...told()}));
    // The keyboard stays in it, also where what it was on is no longer there: another season's posters.
    if (box.open && !box.contains(document.activeElement)) box.querySelector("[data-marked]")?.focus({preventScroll: true});
    rest();
  };
  const first = () => marked(known(), at)[0]?.id || "";
  // What is marked stays in sight. The list keeps where it was moved to when other posters are drawn in it:
  // another season began at the place that the last one was left at, with its marked track above the edge.
  const seen = () => { box.querySelector("[data-marked]")?.scrollIntoView({block: "nearest"}); rest(); };
  const fromTheTop = () => { const all = box.querySelector(".posters"); if (all) all.scrollTop = 0; rest(); };
  function marks(id) { at.mark = id; draw(); seen(); }
  // Where the seasons have no room in one line, the one that is on stays in sight.
  const shown = () => box.querySelector(".seg [aria-pressed=true]")?.scrollIntoView({block: "nearest", inline: "nearest"});
  function season(id) { Object.assign(at, {find: "", season: id}); at.mark = first(); draw(); fromTheTop(); shown(); }
  function picks(id) { box.close(); if (id && id !== chosen()) picked(id); }
  box.setAttribute("data-moves", "");  // for keys.js
  box.addEventListener("click", event => {
    const of = mark => event.target.closest(`[data-${mark}]`)?.dataset[mark];
    if (of("season")) season(of("season"));
    else if (of("track")) picks(of("track"));
    else if (of("picks")) picks(of("picks"));
  });
  // What the pointer or the keyboard is on is what the plate at the end tells of. A pointer that only
  // lies where the dialog opened has not been moved onto anything.
  box.addEventListener("pointermove", event => { const id = event.pointerType === "mouse" && event.target.closest("[data-track]")?.dataset.track; if (id && id !== at.mark) marks(id); });
  box.addEventListener("input", event => { if (event.target.id === "t-find") { at.find = event.target.value; at.mark = first(); draw(); fromTheTop(); } });
  box.addEventListener("scroll", event => { if (event.target.matches?.(".posters")) rest(); }, {capture: true, passive: true});
  addEventListener("resize", () => { if (box.open) rest(); });
  box.addEventListener("keydown", event => {
    const typing = event.target.matches("input"), all = marked(known(), at), i = all.findIndex(t => t.id === at.mark), {key} = event;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (key === "Enter" && !event.target.closest("[data-season],[data-shut]")) { event.preventDefault(); event.stopPropagation(); picks(at.mark); return; }
    if ((key === "f" || key === "/") && !typing) { event.preventDefault(); box.querySelector("#t-find").focus(); return; }
    const seasons = groups(known()).map(([id]) => id), across = Math.max(1, getComputedStyle(box.querySelector(".posters")).gridTemplateColumns.split(" ").length);
    const by = {ArrowDown: across, ArrowUp: -across, ...!typing && {ArrowRight: 1, ArrowLeft: -1, l: 1, h: -1, j: across, k: -across}}[key];
    if (by) { event.preventDefault(); const to = all[Math.max(0, Math.min(all.length - 1, i + by))]; if (to) { marks(to.id); if (!typing) box.querySelector("[data-marked]").focus({preventScroll: true}); } }
    else if (!typing && (key === "[" || key === "]")) { const to = seasons[seasons.indexOf(at.season) + (key === "]" ? 1 : -1)]; if (to) season(to); }
  });
  return {
    open() {
      const all = known(), on = chosen();
      Object.assign(at, {find: "", mark: on || "", season: seasonOf(all, on) || groups(all)[0]?.[0] || ""});
      if (!at.mark) at.mark = first();
      if (!box.open) { draw(); box.showModal(); }
      box.querySelector("[data-marked]")?.focus({preventScroll: true});
      shown();
      seen();  // it has its size only now that it is open, and the track in use may lie under what is in sight
    },
    draw() { if (box.open) draw(); },
  };
}
