// Asks the page's own code to change one screen into another, on as much of a browser's document
// as that code uses: a tree of nodes, read from a screen's text.
//   node patches.mjs PAGE_FOLDER SCREENS.json

import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {patch} = await import(pathToFileURL(`${page}/patch.js`).href);
const screens = Object.values(JSON.parse(readFileSync(given, "utf8")));

const held = {activeElement: null};  // the document, with what has the keyboard
class Node {
  childNodes = []; parent = null; ownerDocument = held; #marks = new Map();
  constructor(nodeType, nodeName, data) { Object.assign(this, {nodeType, nodeName, data}); }
  get attributes() { return [...this.#marks].map(([name, value]) => ({name, value})); }
  hasAttribute(name) { return this.#marks.has(name); }
  getAttribute(name) { return this.#marks.get(name) ?? null; }
  setAttribute(name, value) { this.#marks.set(name, value); }
  removeAttribute(name) { this.#marks.delete(name); }
  get firstChild() { return this.childNodes[0] ?? null; }
  get nextSibling() { return this.parent.childNodes[this.parent.childNodes.indexOf(this) + 1] ?? null; }
  removeChild(node) { this.childNodes.splice(this.childNodes.indexOf(node), 1); node.parent = null; }
  insertBefore(node, next) {
    node.parent?.removeChild(node);
    this.childNodes.splice(next ? this.childNodes.indexOf(next) : this.childNodes.length, 0, node);
    node.parent = this;
  }
}

function read(html) {
  const root = new Node(1, "ROOT"), open = [root];
  for (const [, shuts, name, marks, ends, words] of html.matchAll(/<(\/?)(\w+)([^>]*?)(\/?)>|([^<]+)/g)) {
    if (shuts) { open.pop(); continue; }
    const node = words ? new Node(3, "#text", words) : new Node(1, name.toUpperCase());
    for (const [, mark, says] of (marks || "").matchAll(/([^\s="]+)(?:="([^"]*)")?/g)) node.setAttribute(mark, says ?? "");
    open.at(-1).insertBefore(node, null);
    if (name === "input") node.value = node.getAttribute("value");
    else if (!words && !ends) open.push(node);
  }
  for (const list of all(root).filter(node => node.nodeName === "SELECT")) {
    list.value = (list.childNodes.find(o => o.hasAttribute("selected")) ?? list.firstChild).getAttribute("value");
  }
  return root;
}
const all = node => [node, ...node.childNodes.flatMap(all)];
const says = node => node.nodeType === 3 ? node.data
  : `<${node.nodeName} ${node.attributes.map(a => `${a.name}="${a.value}"`).sort().join(" ")}>${node.childNodes.map(says).join("")}</>`;
const marked = (root, name, value) => all(root).find(node => node.nodeType === 1 && node.getAttribute(name) === value);
// How the page is after that change: whether it says the same as the new screen does, and how many
// of its nodes are not ones it had.
function change(old, html) {
  const had = new Set(all(old));
  patch(old, read(html));
  return {says: says(old) === says(read(html)), new: all(old).filter(node => !had.has(node)).length};
}

const wrong = [];
let tried = 0;
for (let i = 0; i < screens.length; i++) {
  const from = screens[i], to = screens[(i + 1) % screens.length], page = read(from);
  for (const [name, next] of [[`${i} to the next`, to], [`back to ${i}`, from]]) {
    if (!change(page, next).says) wrong.push(name);
    tried++;
  }
}

const line = (key, text) => `<button class="pick" data-watch="${key}"><b>${key}</b>${text}</button>`;
const list = (...lines) => `<div class="p"><div class="h">Training now</div><div class="scroll" data-keep="training">${lines.join("")}</div></div>`;
const numbers = change(read(list(line("wild", "1 %"), line("flat", "2 %"))), list(line("wild", "3 %"), line("flat", "4 %")));

const three = read(list(line("wild", "1 %"), line("flat", "2 %"), line("sure", "3 %"))), wild = marked(three, "data-watch", "wild");
const order = change(three, list(line("sure", "3 %"), line("flat", "2 %"), line("wild", "1 %")));
order.same = marked(three, "data-watch", "wild") === wild;

const choice = (key, time) => `<b>${time}</b><select id="watch">${["wild", "flat"].map(k => `<option value="${k}"${k === key ? " selected" : ""}>${k}</option>`).join("")}</select>`;
const bar = read(choice("wild", "09:00")), select = marked(bar, "id", "watch"), before = says(select);
held.activeElement = select;
patch(bar, read(choice("flat", "09:02")));
const open = {left: says(select) === before && select.value === "wild", rest: says(bar).includes("09:02")};
held.activeElement = null;
select.value = "wild";  // as someone's choice leaves it
patch(bar, read(choice("flat", "09:04")));

const field = (time, words) => `<b>${time}</b><input id="find" type="search" value="${words}">`;
const sift = read(field("09:00", "")), input = marked(sift, "id", "find");
input.value = "cra";  // as someone types it, faster than the page is drawn
held.activeElement = input;
patch(sift, read(field("09:02", "cr")));
const typed = {left: input.value, rest: says(sift).includes("09:02")};
held.activeElement = null;
patch(sift, read(field("09:04", "")));
typed.cleared = input.value;

// A picture that the page's own code draws into its box.
const box = says => `<b>${says}</b><div data-own="camera" data-room="${says}"></div>`;
const drawn = read(box("large")), camera = marked(drawn, "data-own", "camera");
camera.insertBefore(new Node(1, "CANVAS"), null);
patch(drawn, read(box("small")));
const own = {left: says(camera.firstChild), room: camera.getAttribute("data-room")};

// A menu that someone opened, and that was put where it has room.
const menu = now => `<details data-menu><summary>More</summary><div popover="manual"><b>${now}</b></div></details>`;
const head = read(menu("0.30")), hung = marked(head, "popover", "manual"), hangs = marked(head, "data-menu", "");
hangs.setAttribute("open", "");
hung.setAttribute("style", "top:20px");
patch(head, read(menu("0.31")));
const opened = {stays: hangs.hasAttribute("open"), where: hung.getAttribute("style"), rest: says(head).includes("0.31")};

console.log(JSON.stringify({tried, wrong, numbers, order, open, value: select.value, typed, own, opened}));
