// The page at the door of a dashboard on the internet: it asks for the password, or lets somebody
// who has a link with a code choose one.

import {icon, mark} from "./icons.js";

const SHORTEST = 10;  // characters of a new password, as in door.py
const at = id => document.getElementById(id);
const code = location.hash.slice(1), asked = code ? "Save and sign in" : "Sign in";
const password = at("password"), again = at("again"), go = at("go"), why = at("why");

if (code) {
  at("asks").textContent = "Choose a password";
  password.autocomplete = "new-password";
  password.minLength = SHORTEST;
  at("twice").hidden = false;
  again.required = true;
}

// `look` is "no" for what is wrong with the field, "ok" for what is as it should be, or empty.
function say(words, look = "no", field = password) {
  why.classList.toggle("bad", look === "no");
  why.innerHTML = look === "ok" ? mark("ok") : "";
  why.append(words);
  for (const one of [password, again]) one.closest(".entry").classList.toggle("wrong", one === field && !!words && look === "no");
}

// What a new password still needs. An old one is only looked at once it is sent.
function check() {
  if (!code) { say(""); return; }
  const long = password.value.length >= SHORTEST, same = again.value === password.value;
  go.disabled = !(long && same);
  if (long && !same && again.value.length >= password.value.length) say("They are not the same", "no", again);
  else say(`${SHORTEST} characters or more`, long ? "ok" : "");
}

// While the password is on its way the button says so, and one more press sends nothing.
function waits(on) {
  go.setAttribute("aria-busy", on);
  at("does").textContent = on ? "Signing in" : asked;
}

for (const button of document.querySelectorAll("[data-shows]")) {
  const field = at(button.dataset.shows);
  button.setAttribute("aria-label", "Show the password");
  const draw = () => {
    const shown = field.type === "text";
    button.setAttribute("aria-pressed", shown);
    button.innerHTML = icon("eye", shown ? "hot" : "");
  };
  button.addEventListener("click", () => { field.type = field.type === "text" ? "password" : "text"; draw(); field.focus(); });
  draw();
}
for (const field of [password, again]) field.addEventListener("input", check);

at("door").addEventListener("submit", async event => {
  event.preventDefault();
  if (go.getAttribute("aria-busy") === "true") return;
  waits(true);
  say("");
  try {
    const sent = {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({password: password.value, code})};
    const answer = await (await fetch("/door", sent)).json();
    if (!answer.why) { location.replace("/"); return; }
    say(answer.why);
  } catch {
    say("The site can't be reached.");
  }
  waits(false);
  password.select();
});

waits(false);
check();
