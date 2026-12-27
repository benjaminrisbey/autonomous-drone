// The one search of the site, on "/": the runs, the pilots, the flights and the screens, all in one
// list. The arrows go along it and Enter opens what is marked.

import {esc, percent} from "./draw.js";
import {drawing} from "./drawings.js";
import {icon, mark} from "./icons.js";
import {clean, stands} from "./order.js";
import {PARTS, TABS, flown} from "./parts.js";
import {show} from "./patch.js";

const MOST = 6;  // of each kind, once something is looked for

// Whether every word that was typed is somewhere in it, in any order.
const words = typed => typed.toLowerCase().split(/\s+/).filter(Boolean);
export const like = (said, typed) => { const all = said.toLowerCase(); return words(typed).every(word => all.includes(word)); };

// What is found of it stands out.
function lit(says, typed) {
  const at = words(typed).map(word => [says.toLowerCase().indexOf(word), word.length]).filter(([i]) => i >= 0).sort((a, b) => a[0] - b[0])[0];
  return at ? `${esc(says.slice(0, at[0]))}<u>${esc(says.slice(at[0], at[0] + at[1]))}</u>${esc(says.slice(at[0] + at[1]))}` : esc(says);
}

// The groups of what is found: [its name, [{href, icon, name, says, value, look}]].
export function found({runs = [], flights = [], tracks = {}, race = null, flies = true}, typed) {
  const screens = [...TABS.map(([id, name]) => ({href: `/#tab=${id}`, icon: icon("training"), name, says: "Training"})),
    ...PARTS.slice(1).filter(([id]) => flies || id !== "fly").map(([id, name, href]) => ({href, icon: icon(id), name, says: ""}))];
  const run = r => { const {kind, share} = stands(r); return {href: `/#tab=now&watch=${encodeURIComponent(r.key)}`, icon: mark(kind, "", share), name: r.key, says: [r.banner, r.heard, race === r.name ? "standard pilot" : ""].filter(Boolean).join(", "), value: r.tests.length ? percent(clean(r)) : r.alive ? percent(r.share) : "", more: `${r.parent || ""} ${r.machine || ""}`}; };
  const flight = f => ({href: `/flights#run=${encodeURIComponent(f.key)}`, icon: f.track ? drawing(f.track) : icon("file"), name: tracks[f.track]?.short || f.track || f.file || f.key, says: [f.track ? flown(f).small.replace(`, ${f.track}`, "") : "", f.written].filter(Boolean).join(", "), value: f.most ? `${Math.round(f.points)}` : "", look: f.passed ? "good" : f.passed === false ? "bad" : "", more: `${f.key} ${f.track || ""}`});
  const groups = [["Runs", runs.map(run)], ["Flights", flights.map(flight)], ["Screens", screens]];
  // Whose name is like that comes before those of which something else is.
  const fits = all => all.filter(one => like(`${one.name} ${one.says} ${one.more || ""}`, typed)).sort((a, b) => like(b.name, typed) - like(a.name, typed));
  return groups.map(([name, all]) => [name, fits(all).slice(0, typed ? MOST : 4)]).filter(([, some]) => some.length);
}

function drawn(groups, typed, at) {
  let i = 0;
  const line = one => `<a href="${esc(one.href)}" role="option" id="hit-${i}" aria-selected="${i++ === at}">${one.icon}<b>${lit(one.name, typed)}</b><span class="q cut grow">${lit(one.says, typed)}</span><span class="${one.look || "q"}">${esc(one.value || "")}</span></a>`;
  return groups.map(([name, some]) => `<h3>${name}</h3>${some.map(line).join("")}`).join("") || `<div class="empty">${icon("search")}<b>Nothing is like that</b></div>`;
}

// ---- In the browser.

// `state()` is the dashboard's last answer to /state, and `dialog` makes a dialog as in dialogs.js.
// Gives what opens the search.
export function searching(dialog, state) {
  const box = dialog("palette", "Search");
  box.draw(`<div class="find">${icon("search")}<input type="text" role="combobox" aria-expanded="true" aria-controls="hits" aria-label="Search runs, flights and screens" placeholder="Search" autocomplete="off" spellcheck="false"><kbd data-shut>Esc</kbd><button class="btn bare only" data-shut aria-label="Close">${icon("shut")}</button></div><div class="hits" id="hits" role="listbox"></div>`);
  const field = box.querySelector("input"), hits = box.querySelector(".hits");
  let flights = [], tracks, at = 0;

  function draw() {
    const told = state();
    show(hits, drawn(found({runs: told?.runs, race: told?.race?.name, flies: !told?.only_shows, flights, tracks}, field.value.trim()), field.value.trim(), at));
    field.setAttribute("aria-activedescendant", `hit-${at}`);
  }
  function mark(to) {
    at = Math.max(0, Math.min(hits.querySelectorAll("a").length - 1, to));
    draw();
    hits.querySelector("[aria-selected=true]")?.scrollIntoView({block: "nearest"});
  }
  field.addEventListener("input", () => mark(0));
  box.addEventListener("keydown", event => {
    const by = {ArrowDown: 1, ArrowUp: -1}[event.key];
    if (by) { event.preventDefault(); mark(at + by); }
    else if (event.key === "Enter") { event.preventDefault(); hits.querySelector("[aria-selected=true]")?.click(); }
  });
  hits.addEventListener("pointermove", event => {
    const over = event.target.closest("a");
    if (over && over.getAttribute("aria-selected") !== "true") mark([...hits.querySelectorAll("a")].indexOf(over));
  });
  hits.addEventListener("click", event => { if (event.target.closest("a")) box.close(); });

  return async () => {
    if (box.open) return;
    field.value = "";
    at = 0;
    draw();
    box.showModal();
    field.focus();
    try {
      const [list, known] = await Promise.all(["/flights/list", ...tracks ? [] : ["/flights/tracks"]].map(from => fetch(from)));
      if (known?.ok) tracks = await known.json();
      if (list.ok) flights = (await list.json()).sort((a, b) => b.at - a.at);
      draw();
    } catch { /* then it finds runs and screens */ }
  };
}
