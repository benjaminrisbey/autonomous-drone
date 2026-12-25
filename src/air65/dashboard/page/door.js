// The page at the door of a dashboard on the internet: it asks for the password, or lets somebody
// who has a link with a code choose one.

const at = id => document.getElementById(id);
const code = location.hash.slice(1);
if (code) {
  at("asks").textContent = "Choose a password, 10 characters or more";
  at("password").autocomplete = "new-password";
  at("password").minLength = 10;
  at("go").textContent = "Save";
}

at("door").addEventListener("submit", async event => {
  event.preventDefault();
  at("go").disabled = true;
  at("why").textContent = "";
  try {
    const sent = {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({password: at("password").value, code})};
    const answer = await (await fetch("/door", sent)).json();
    if (!answer.why) { location.replace("/"); return; }
    at("why").textContent = answer.why;
  } catch {
    at("why").textContent = "The site can't be reached.";
  }
  at("go").disabled = false;
});
