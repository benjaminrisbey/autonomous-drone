// The pieces that every page of the site is put together from: the plate that names a state in one
// large word, the panels with their names on slanted plates, buttons, tabs and bars. Everything here
// makes text, as in draw.js. How it looks is in site.css.
//
// A colour is one of its names there: lime, cyan, orange, green, violet, pink, lilac, indigo, blue,
// red or grey. Each stands for a subject, and a panel wears that of what it tells.

import {esc, fix, real, sure, tenth} from "./draw.js";
import {icon} from "./icons.js";

const WIDE = {I: .5, J: .8, M: 1.35, W: 1.5, " ": .5, ".": .45, ",": .45, 1: .75};  // of letters, against the others
// How wide a word is in the large letters, in letters: site.css makes it as large as its plate.
export const letters = word => Math.max(2.6, [...word.toUpperCase()].reduce((sum, c) => sum + (WIDE[c] ?? 1), 0)).toFixed(2);

// What goes on, at the top of the left column: one word, what it is of with a number to it, and where
// there is more to say a line below. `more` is what the browser says of it.
export const plate = ({word, colour, name = "", value = "", says = "", more = ""}) => `<section class="plate" aria-label="${esc(word)}"${more ? ` title="${esc(more)}"` : ""}><div class="state ${colour}"><h1 style="--letters:${letters(word)}">${esc(word)}</h1><p><b class="cut">${esc(name)}</b><b>${esc(value)}</b></p></div>${says && `<div class="says cut">${esc(says)}</div>`}</section>`;

// The head of a panel: its name on a plate, and what stands at its right end, which is text of the
// page and not of somebody else.
export const head = (name, colour, right = "") => `<div class="h"><h2 class="tag ${colour}">${name}</h2><i class="hatch ${colour}"></i><div class="right">${/</.test(right) ? right : `<span class="cut">${right}</span>`}</div></div>`;
export const panel = (look, name, colour, right, body, more = "") => `<section class="p ${look}"${more}>${head(name, colour, right)}${body}</section>`;
// The large dark one in the middle of a page, with what it shows, in what, and what else there is of it.
export const stage = (look, name, colour, unit, right, body) => `<section class="p stage ${look}"><div class="h"><h2 class="tag ${colour}">${name}</h2>${unit ? `<span class="unit">${unit}</span>` : ""}<div class="right">${right}</div></div>${body}</section>`;

// A button is two plates: what it does, and at its end the key for it or a sign. `marks` is what the
// element carries, as text that starts with a space. A link looks the same. Where there is no keyboard,
// a key at the end gives way to an arrow; the look "keyed" is for a button that already shows which way
// it goes, and so loses its second plate there.
export const end = (sign = "next") => `<span class="end">${sign.length === 1 || /^(Esc|Space|Enter)$/.test(sign) ? `<kbd>${sign}</kbd>` : icon(sign)}</span>`;
// A key with a name has a wider end, .word, and one with a long name, .spelt, a wider one still.
const looks = (look, sign) => `btn two${look && ` ${look}`}${/^(Esc|Space|Enter)$/.test(sign) ? " word" : ""}${/^(Space|Enter)$/.test(sign) ? " spelt" : ""}`;
export const button = (says, marks, {look = "", sign = "next"} = {}) => `<button class="${looks(look, sign)}"${marks}><span class="cut">${says}</span>${end(sign)}</button>`;
export const link = (says, href, {look = "", sign = "next", marks = ""} = {}) => `<a class="${looks(look, sign)}" href="${esc(href)}"${marks}><span class="cut">${says}</span>${end(sign)}</a>`;

// What shuts whatever lies over the page. It stands at the top right of each, and is the same on all.
// Where there is no keyboard, a cross stands where the key does.
export const closes = (marks = " data-shut", look = "small") => `<button class="btn two ${look} word shuts"${marks}><span class="cut">Close</span><span class="end"><kbd>Esc</kbd>${icon("shut", "small")}</span></button>`;

// Which keys do what in a list, at its foot, said the same way everywhere: [["j k", "move"], ["Enter", "open"]].
// Of the keys, what stands between spaces is one.
export const keys = (some, look = "") => `<div class="keys${look && ` ${look}`}">${some.map(([caps, says]) => `<span>${caps.split(" ").map(key => `<kbd>${esc(key)}</kbd>`).join("")}${esc(says)}</span>`).join("")}</div>`;

// A few things to choose from, as slanted tabs. `what` is what a press on one chooses.
export const tabs = (kinds, chosen, what, says) => `<div class="seg" role="group" aria-label="${says}">${kinds.map(([key, name]) => `<button data-${what}="${esc(key)}" aria-pressed="${key === chosen}">${esc(name)}</button>`).join("")}</div>`;
// One name of a few, on a small slanted plate.
export const flag = (colour, says, more = "") => `<span class="flag ${colour}"${more}>${esc(says)}</span>`;
// A slanted mark in a colour, beside what it is the colour of.
export const chip = colour => `<i class="chip ${colour}"></i>`;

// A share of a whole as a slanted bar. `aim` is a place on it to be reached or not to be passed.
export const bar = (share, colour, aim = null) => `<div class="slab ${colour}"><i style="width:${(100 * Math.min(1, Math.max(0, share || 0))).toFixed(1)}%"></i>${aim == null ? "" : `<s style="left:${(100 * aim).toFixed(1)}%"></s>`}</div>`;
// The same as rows of small cells that run from blue to lime, the wider and the higher the longer.
export const cells = share => `<div class="cells"><i style="clip-path:inset(0 ${(100 - 100 * Math.min(1, Math.max(0, share || 0))).toFixed(2)}% 0 0)"></i></div>`;
// And upright, as a stack of slats, as high as the room it is given.
export const slats = (share, colour) => `<div class="slats ${colour}"><i style="clip-path:inset(${(100 - 100 * Math.min(1, Math.max(0, share || 0))).toFixed(2)}% 0 0 0)"></i></div>`;

// A number in the large letters with its unit in small ones.
export const big = (value, unit = "") => `<b class="big">${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}</b>`;
// The name of a run in the large letters. Runs that differ by their last letters alone are often long,
// so where one has too little room it is cut before those.
const TAIL = 3, LONG = 8;
export const title = (name, marks = "") => { const at = name.length > LONG ? name.length - TAIL : name.length; return `<b class="big titled"${marks}><span class="cut">${esc(name.slice(0, at))}</span>${esc(name.slice(at))}</b>`; };
// The same under its name.
export const stat = (name, value, unit = "", more = "") => `<div class="stat"${more}><span>${esc(name)}</span>${big(value, unit)}</div>`;
// A value as a program said it, in its number and its unit: "67 °C", "1 h 40 min".
export const split = said => { const [, value, unit] = /^([\d.,:−–-]+)\s*(\D*)$/.exec(String(said ?? "")) || [null, String(said ?? "–"), ""]; return [value, unit]; };

// Where something is looked for in a list. `key` puts the keyboard there.
export const field = (id, says, value, key = "f") => `<label class="field">${icon("search", "small")}<input id="${id}" type="search" placeholder="${says}" aria-label="${says}" autocomplete="off" spellcheck="false" value="${esc(value || "")}">${key ? `<kbd>${key}</kbd>` : ""}</label>`;

// A box with a drop-down in it: its name small, over what is chosen. Each choice is [value, name] or
// [value, name, how many there are of it]. The box is lime while another than the first is chosen,
// unless `set` says otherwise: an order is no narrowing.
export const picker = (id, name, some, now, {set = now !== some[0]?.[0], marks = ` data-pick="${id}"`} = {}) => `<div class="picker${set ? " set" : ""}"><label for="pick-${id}">${name}</label><select id="pick-${id}"${marks}>${some.map(([key, says, n]) => `<option value="${esc(key)}"${key === now ? " selected" : ""}${n == null ? "" : ` data-n="${n}"`}>${esc(says)}</option>`).join("")}</select></div>`;

// How a test went on one track: its name, how many flew clean, as a bar and in per cent, and under
// those the middle drone's three laps beside the best human's, green where they beat it. `aim` is
// another pilot's share there, as a line on the bar. A name with its season in it has more room.
export const did = (name, test, human, aim = null) => `<div class="did${/^S\d+ /.test(name) ? " long" : ""}"><b class="cut" title="${esc(name)}">${esc(name)}</b>${bar(test.share, sure(test.share), aim)}<b>${tenth(test.share)} %</b><span class="s ${test.beats?.length ? "good" : "q"}">${fix(test.run_s, 2)} s</span><span class="s q">${real(human) ? `human ${fix(human, 2)}` : ""}</span></div>`;
