// The menu that every page of the site has at the left end of its top bar: the parts of the site,
// each of which leads to the others in the same window. Its look is in site.css.
//
// Training and Fly are one page, so going from one to the other loads nothing anew, and a drone
// in the air keeps its page. Flights is a page of its own.
//
// Each part is come back to as it was left, with the menu as with the browser's own button. For
// that a page keeps what it shows, such as the run that is open, in its address after the #.

export const PARTS = [["training", "Training", "/#"], ["flights", "Flights", "/flights"], ["fly", "Fly", "/#tab=fly"]];

// The menu, on the part of that name.
export const parts = on => `<nav class="parts" aria-label="Parts of the site">${PARTS.map(([id, name, address]) => `<a class="part${id === on ? " on" : ""}" href="${address}" data-part="${id}"${id === on ? ` aria-current="page"` : ""}>${name}</a>`).join("")}</nav>`;

// Where a press on the menu leads: to the address that the part was left at. `kept` is where the
// browser keeps those, for as long as the window is open.
export function leads(from, to, here, kept) {
  try {
    kept.setItem(`part ${from}`, here);
    return kept.getItem(`part ${to}`);
  } catch {
    return null;  // a browser that is set to keep nothing: then to the part's own address
  }
}

// Has the menu of this page lead there. Called once, by the page's own code.
export function remember() {
  document.addEventListener("click", event => {
    const link = event.target.closest("[data-part]");
    if (!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const from = link.parentNode.querySelector(".on")?.dataset.part;
    if (!from || from === link.dataset.part) return;
    const left = leads(from, link.dataset.part, location.pathname + (location.hash || "#"), sessionStorage);
    if (!left) return;
    event.preventDefault();
    location.assign(left);
  });
}
