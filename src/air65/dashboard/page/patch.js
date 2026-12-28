// Changes a part of the page into what a screen says now, and leaves alone all that stays.
//
// A screen is drawn anew every two seconds. If its elements were thrown away and made again each
// time, a press that began just before would be lost, a list would jump back to its top, and what
// a pointer rests on or has opened would shut. So the elements are kept: only what differs from
// what was drawn before is changed.

const ELEMENT = 1, TEXT = 3;  // kinds of node, as the browser numbers them
const SVG = "http://www.w3.org/2000/svg";

// What a node is known by among its neighbours: an element by its id, or by the first of its data-
// marks and what that says, and any other node only by its kind. Of those that are known by the
// same, the first is the first again.
export function known(node) {
  if (node.nodeType !== ELEMENT) return node.nodeName;
  const mark = [...node.attributes].find(a => a.name === "id" || a.name.startsWith("data-"));
  return node.nodeName + (mark ? ` ${mark.name}=${mark.value}` : "");
}

// Whether a <details> is open is up to whoever looks at the page, and where a menu lies to what opened it.
const theirs = (node, name) => node.nodeName === "DETAILS" && name === "open" || node.hasAttribute("popover") && name === "style";
function attributes(old, now) {
  for (const {name} of [...old.attributes]) if (!now.hasAttribute(name) && !theirs(old, name)) old.removeAttribute(name);
  for (const {name, value} of [...now.attributes]) if (old.getAttribute(name) !== value) old.setAttribute(name, value);
}

// Makes `old`, which is on the page, the same as `now`, which is not. The nodes of `now` that are
// new are taken from it. A list to choose from that has the keyboard may be open, so it is left
// as it is until it is let go, and so is what is being typed. What is inside an element marked with
// data-own was put there by the page's own code, which alone changes it.
export function patch(old, now) {
  const waiting = new Map();
  for (const node of now.childNodes) waiting.set(known(node), (waiting.get(known(node)) || 0) + 1);
  const kept = new Map();
  for (const node of [...old.childNodes]) {
    const name = known(node), left = waiting.get(name) || 0;
    if (!left) { old.removeChild(node); continue; }
    waiting.set(name, left - 1);
    kept.set(name, [...kept.get(name) || [], node]);
  }
  let next = old.firstChild;  // the first of the old nodes that has not had its turn
  for (const node of [...now.childNodes]) {
    const same = (kept.get(known(node)) || []).shift();
    if (!same) { old.insertBefore(node, next); continue; }
    if (same === next) next = next.nextSibling;
    else old.insertBefore(same, next);
    if (node.nodeType === TEXT) { if (same.data !== node.data) same.data = node.data; continue; }
    if (node.nodeType !== ELEMENT) continue;
    const chosen = node.nodeName === "SELECT" || node.nodeName === "INPUT";
    if (chosen && same === same.ownerDocument.activeElement) continue;
    const value = chosen && node.value;  // before its options are taken from it
    attributes(same, node);
    if (node.hasAttribute("data-own")) continue;
    patch(same, node);
    if (node.type === "checkbox") same.checked = node.hasAttribute("checked");
    else if (chosen && same.value !== value) same.value = value;  // which its marks alone no longer decide once someone chose or typed
  }
}

// Has `where` show that, by the same way. Nothing is done if it does already.
export function show(where, html) {
  if (where.said === html) return;
  where.said = html;
  const now = document.createElement("template"), drawn = where.namespaceURI === SVG;
  now.innerHTML = drawn ? `<svg>${html}</svg>` : html;  // or its pieces would not be read as a drawing's
  patch(where, drawn ? now.content.firstChild : now.content);
}
