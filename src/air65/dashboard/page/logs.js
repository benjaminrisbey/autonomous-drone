// Opens a log: from a file of this device, dropped on the page or chosen, or from Google Drive, where
// the logs are in folders by track, and in each what passed and what failed.

import {dialog, head, toast} from "./dialogs.js";
import {esc} from "./draw.js";
import {icon, mark} from "./icons.js";
import {like} from "./order.js";
import {button} from "./plates.js";

const $ = id => document.getElementById(id);
const answered = async (path, told) => { const reply = await fetch(path, told); if (!reply.ok) throw Object.assign(new Error(`${reply.status}`), {status: reply.status}); return reply.json(); };

// When a flight was, as the name of its log says.
function flownAt(name) {
  const at = name.match(/^(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)/);
  return at ? new Date(at[1], at[2] - 1, at[3], at[4], at[5]).toLocaleString("en-GB", {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"}) : name;
}

// The flights of Google Drive that `find` is said of, in their folders.
export function folders(flights, find, open) {
  const some = flights.filter(f => like([f.name, flownAt(f.name), f.about, ...f.folders], find)), tracks = Map.groupBy(some, f => f.folders[0] || "Other flights");
  const line = f => `<button class="log" data-drive="${esc(f.id)}" data-key="${esc(f.key || "")}">${mark({Passed: "ok", Failed: "no"}[f.folders[1]] || "cut", esc(f.folders[1] || ""))}<span class="at">${esc(flownAt(f.name))}</span><span class="q cut grow">${esc(f.about)}</span>${icon("next", "small")}</button>`;
  return [...tracks].sort(([a], [b]) => a.localeCompare(b)).map(([track, those], i) => `<details data-track="${esc(track)}"${find || !i && open ? " open" : ""}><summary>${icon("next", "small")}<b class="grow cut">${esc(track)}</b><span class="q">${those.length}</span></summary>${those.sort((a, b) => b.name.localeCompare(a.name)).map(line).join("")}</details>`).join("")
    || `<div class="empty">${icon("search")}<b>No flight is like that</b></div>`;
}

// Called once. `opened(key)` is told which flight was brought, and may take a while over it.
export function logs(opened) {
  const box = dialog("opening", "Open a file");
  let there = null, why = "", find = "";  // what is in Google Drive, or why that isn't known

  function draw() {
    const flights = there ? there.length ? folders(there, find, true) : `<div class="empty">${icon("flights")}<b>No flight is there yet</b></div>` : why ? `<div class="empty">${icon("warn")}<b>${esc(why)}</b></div>` : `<div class="bones"><i class="bone"></i><i class="bone"></i><i class="bone"></i></div>`;
    box.draw(`${head("Open a file")}<div class="body"><div class="drop"><span class="grow"><b>Drop a file here</b><span class="q s">.bbl .bfl .txt .jsonl</span></span>${button("Choose a file", " data-file", {look: "main", sign: "file"})}</div>
<div class="between"><h3>Google Drive</h3>${there?.length ? `<label class="field">${icon("search", "small")}<input type="search" id="d-find" placeholder="Find a flight" aria-label="Find a flight in Google Drive" autocomplete="off" spellcheck="false"></label>` : ""}</div><div class="drive">${flights}</div></div>`);
  }

  async function look() {
    try {
      const told = await answered("/flights/drive");
      [there, why] = [told.flights, told.flights ? "" : told.why];
    } catch (error) { [there, why] = [null, `Google Drive did not answer (${error.message})`]; }
    if (box.open) draw();
  }

  // Has a flight brought by `asks`, and played. `name` is what is being read.
  async function bring(name, asks) {
    if (box.open) box.close();
    const done = toast(`Reading ${name}`, "busy");
    try {
      const {key, why} = await asks();
      if (key) await opened(key); else toast(`${name} can't be played: ${why}`, "no");
    } catch (error) {
      toast(error.status === 403 ? "A file can only be opened on the dashboard's own computer" : `${name} could not be opened (${error.message})`, "no");
    }
    done();
  }
  const take = file => file && bring(file.name, () => answered(`/flights/open?name=${encodeURIComponent(file.name)}`, {method: "POST", body: file}));

  box.addEventListener("click", event => {
    if (event.target.closest("[data-file]")) { $("file").click(); return; }
    const log = event.target.closest("[data-drive]");
    if (!log) return;
    const {drive: id, key} = log.dataset;  // one that is on the dashboard's own computer too is played from there
    bring("the flight", async () => key ? {key} : answered(`/flights/fetch?id=${encodeURIComponent(id)}`, {method: "POST"}));
  });
  box.addEventListener("input", event => { if (event.target.id === "d-find") { find = event.target.value.trim(); draw(); } });
  $("file").addEventListener("change", () => { take($("file").files[0]); $("file").value = ""; });
  addEventListener("dragover", event => { event.preventDefault(); document.body.classList.add("dropping"); });
  addEventListener("dragleave", event => { if (!event.relatedTarget) document.body.classList.remove("dropping"); });
  addEventListener("drop", event => { event.preventDefault(); document.body.classList.remove("dropping"); take(event.dataTransfer.files[0]); });

  return () => { find = ""; draw(); box.showModal(); look(); };
}
