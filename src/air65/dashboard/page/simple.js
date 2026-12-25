// How much every page shows: only what somebody needs who has never seen it, or all there is. The
// choice holds for the whole site, and the browser keeps it. Who never chose is new here.

const KEPT = "shows everything", SKIPPED = "skips the first page";
const read = (name = KEPT) => { try { return localStorage.getItem(name) === "yes"; } catch { return false; } };
const keep = (name, on) => { try { localStorage.setItem(name, on ? "yes" : "no"); } catch { /* it holds until the page is left */ } };
let all = read();

export const simple = () => !all;

// Whether the first page, start.js, is no longer to be shown on a visit.
export const skips = () => read(SKIPPED);
export const skip = on => keep(SKIPPED, on);

// Called once by each page's own code. `changed` is called when somebody chose, here or in another
// window of the site.
export function choosing(changed) {
  document.addEventListener("click", event => {
    const chosen = event.target.closest?.("[data-shows]");
    if (!chosen) return;
    all = chosen.dataset.shows === "everything";
    keep(KEPT, all);
    changed();
  });
  addEventListener("storage", event => { if (event.key === KEPT) { all = read(); changed(); } });
}
