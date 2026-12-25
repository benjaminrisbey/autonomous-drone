// How much every page shows: only what somebody needs who has never seen it, or all there is. The
// choice holds for the whole site, and the browser keeps it. Who never chose is new here.

const KEPT = "shows everything";
const read = () => { try { return localStorage.getItem(KEPT) === "yes"; } catch { return false; } };
let all = read();

export const simple = () => !all;

// Called once by each page's own code. `changed` is called when somebody chose, here or in another
// window of the site.
export function choosing(changed) {
  document.addEventListener("click", event => {
    const chosen = event.target.closest?.("[data-shows]");
    if (!chosen) return;
    all = chosen.dataset.shows === "everything";
    try { localStorage.setItem(KEPT, all ? "yes" : "no"); } catch { /* it holds until the page is left */ }
    changed();
  });
  addEventListener("storage", event => { if (event.key === KEPT) { all = read(); changed(); } });
}
