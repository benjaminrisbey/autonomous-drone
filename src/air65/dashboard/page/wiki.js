// The wiki: how to train a pilot, what can be set and why, and the way from there to a flight. Its
// words are in wiki-text.js. All that leads anywhere is a plain link with its place in the address,
// so that the browser's own button leads back, and any place can be sent to somebody.

import {esc} from "./draw.js";
import {PAGES} from "./wiki-text.js";

const FOUND = 12;  // the most that a search lists
const AROUND = 34;  // so many letters stand before the word that was found
const HINT = 110;  // and so many are shown in all

export const name = option => `option-${option}`;
const pageOf = place => PAGES.find(([, , sections]) => sections.some(([id, , blocks]) => id === place || blocks.some(block => block.settings?.some(({option}) => name(option) === place))))?.[0];
export const address = (page, place = "") => `#tab=wiki&page=${page}${place && `&place=${place}`}`;
export const open = page => PAGES.find(([id]) => id === page) || PAGES[0];

// The names of its pages, for the menu.
export const pages = on => PAGES.map(([id, says]) => {
  const here = id === open(on)[0];
  return `<a class="tab${here ? " on" : ""}" href="${address(id)}"${here ? ` aria-current="page"` : ""}>${says}</a>`;
}).join("");

// Words with their marks. A name in bold that is a run's leads to that run, where there is one.
const words = (says, runs = []) => esc(says)
  .replace(/`([^`]+)`/g, "<code>$1</code>")
  .replace(/\*\*([^*]+)\*\*/g, (_, bold) => {
    const run = runs.find(r => r.name === bold);
    return run ? `<a class="leads" href="#tab=runs&amp;run=${encodeURIComponent(run.key)}"><b>${bold}</b></a>` : `<b>${bold}</b>`;
  })
  .replace(/\[([^\]]+)\]\(([\w-]+)\)/g, (_, text, place) => `<a class="leads" href="${esc(address(pageOf(place), place))}">${text}</a>`);
const plain = says => says.replace(/\[([^\]]+)\]\([\w-]+\)/g, "$1").replace(/\*\*|`/g, "");

// What an option is set to, in few letters. Of the tracks only their numbers are said.
export function shown(value, none = "–") {
  if (value == null) return none;
  if (typeof value === "boolean") return value ? "on" : "off";
  return [value].flat().join(" ").replace(/\btrack(?=\d)/g, "");
}

const setting = ({option, usual, ours, says, does, change}, runs) => {
  const [had, has] = [shown(usual, says), shown(ours, says)];
  return `<div class="opt" id="w-${name(option)}"><div class="opt-name"><code>--${option}</code></div><div class="opt-is"><i>Usual</i>${esc(had)}</div><div class="opt-is${had === has ? "" : " other"}"><i>Ours</i>${esc(has)}</div><div>${words(does, runs)}</div><div>${words(change, runs)}</div></div>`;
};

function block(holds, runs, id, copied) {
  if (typeof holds === "string") return `<p>${words(holds, runs)}</p>`;
  if (holds.steps) return `<ol>${holds.steps.map(step => `<li>${words(step, runs)}</li>`).join("")}</ol>`;
  if (holds.run) return `<div class="types"><pre tabindex="0">${esc(holds.run)}</pre><button class="mk" data-copy="${id}">${copied === id ? "Copied" : "Copy"}</button></div>`;
  if (holds.care) return `<p class="care">${words(holds.care, runs)}</p>`;
  if (holds.settings) return `<div class="opts"><div class="opt opt-heads"><div>Setting</div><div>Usual</div><div>Ours</div><div>What it does</div><div>When to change it</div></div>${holds.settings.map(one => setting(one, runs)).join("")}</div>`;
  return `<table><thead><tr>${holds.heads.map(head => `<th>${esc(head)}</th>`).join("")}</tr></thead><tbody>${holds.rows.map(row => `<tr>${row.map((cell, i) => `<td data-under="${esc(holds.heads[i])}">${words(cell, runs)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

// All that a search can find: each section, and each option by itself.
const said = blocks => blocks.flatMap(b => typeof b === "string" ? b : b.steps || b.run || b.care || (b.rows ? b.rows.map(row => row.join(" ")) : [])).map(plain).join(" ");
const PLACES = PAGES.flatMap(([page, of, sections]) => sections.flatMap(([id, title, blocks]) => [
  {page, of, id, title, text: said(blocks)},
  ...blocks.flatMap(b => b.settings || []).map(({option, does, change}) => ({page, of, id: name(option), title: `--${option}`, text: plain(`${does} ${change}`)})),
]));

// The places in which every word is found, first those that have them in their names.
export function finds(typed) {
  const asked = typed.toLowerCase().split(/\s+/).filter(Boolean);
  if (!asked.length) return [];
  const has = text => asked.every(word => text.toLowerCase().includes(word));
  const found = PLACES.filter(({title, text}) => has(`${title} ${text}`));
  return [...found.filter(({title}) => has(title)), ...found.filter(({title}) => !has(title))].slice(0, FOUND);
}

function hint({text}, typed) {
  const at = Math.max(0, text.toLowerCase().indexOf(typed.toLowerCase().trim().split(/\s+/)[0]) - AROUND);
  const from = at && text.indexOf(" ", at) + 1;
  const to = from + HINT < text.length ? text.lastIndexOf(" ", from + HINT) : text.length;
  return `${from ? "… " : ""}${text.slice(from, to)}${to < text.length ? " …" : ""}`;
}

// A row of the list: what it leads to, and what is said of it.
const row = (page, place, title, of = "", says = "") => `<a href="${esc(address(page, place))}"><b>${esc(title)}</b>${of ? `<span>${esc(of)}</span>` : ""}${says ? `<small>${esc(says)}</small>` : ""}</a>`;

export function wiki({picks, state, copied = ""}) {
  const [page, , sections] = open(picks.page), typed = picks.seek || "", found = finds(typed), runs = state?.runs || [];
  const list = typed ? found.map(place => row(place.page, place.id, place.title, place.of, hint(place, typed))).join("") || `<p class="note">Nothing found</p>` : sections.map(([id, title]) => row(page, id, title)).join("");
  return `<div class="wiki"><div class="p wiki-side"><input type="search" id="seek" placeholder="Search the wiki" aria-label="Search the wiki" autocomplete="off" value="${esc(typed)}"><nav class="wiki-list${typed ? " found" : ""}" aria-label="${typed ? "Found" : "On this page"}">${list}</nav></div>`
    + `<div class="wiki-page">${sections.map(([id, title, blocks]) => `<section class="p" id="w-${id}"><h2>${esc(title)}</h2>${blocks.map((holds, i) => block(holds, runs, `${id}-${i}`, copied)).join("")}</section>`).join("")}</div></div>`;
}
