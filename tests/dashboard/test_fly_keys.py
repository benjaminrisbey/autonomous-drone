"""What the keys do on Fly, pressed in a real browser on the page's own code. The ground station is
made up: it says what a test has it say, and what it is told is noted."""

from pathlib import Path
from typing import Any

import pytest

from browser import BROWSER, beside_the_page, found

pytestmark = pytest.mark.skipif(BROWSER is None, reason="needs Chrome, to press keys in it")

FLY = """<!doctype html><title></title><link rel="stylesheet" href="site.css">
<header id="heading"></header><div id="fly"><div id="fly-screen"></div>
<div id="fly-settings" hidden></div></div>
<script>
const choice = {plan: "hover", laps: 1, track: "track1", policy: "", start_volts: 4, number: 1,
  find_gates: false, limits: {video_s: .3, unsure_s: .5}};
const scene = {version: 1, real: true, choice, limits: {...choice.limits}, camera: [4, 3],
  usual: {start_volts: 4}, walls: [-5, 5, -4, 4], view: [-5, 5, -4, 4]};
const station = {motors: false, state: "ready", can: ["start", "choose"], checks: [], scene: 1};
let answers = true, sent = [];
window.fetch = async (address, asked = {}) => {
  const what = address.split("/").at(-1).split("?")[0];
  if (asked.method === "POST") { sent.push(what); return {ok: true}; }
  if (!answers) throw new Error("no answer");
  return {ok: true, json: async () => structuredClone(what === "scene" ? scene : station)};
};
const wait = ms => new Promise(done => setTimeout(done, ms));
const key = (type, name, more = {}) => document.body.dispatchEvent(
  new KeyboardEvent(type, {key: name, bubbles: true, cancelable: true, ...more}));
const press = async name => { key("keydown", name); key("keyup", name); await wait(20); };
const hold = async name => { key("keydown", name); await wait(1200); key("keyup", name); };
const taken = () => sent.splice(0);
const set = document.getElementById("fly-settings");
const opened = async () => {
  document.querySelector('[data-open="settings"]').click();
  await wait(50);
  return !set.hidden;
};
</script>
<script type="module">
import {attend} from "./fly.js";
import {helping, moving} from "./keys.js";
const said = {};
moving({off: () => station.motors, on: () => "fly"});
attend("fly", {here: true, station: {up: true, port: 1}});
await wait(500);
SCRIPT
document.title = JSON.stringify(said);
</script>"""


@pytest.fixture
def flown(tmp_path: Path):
    """What a script finds that presses keys on Fly. Its clock runs ahead, so nothing waits."""
    with beside_the_page(tmp_path) as (folder, address):

        def asked(script: str) -> dict[str, Any]:
            (folder / "asks.html").write_text(FLY.replace("SCRIPT", script), encoding="utf-8")
            return found(f"{address}/asks.html", tmp_path, "--virtual-time-budget=60000")

        yield asked


def test_esc_stops_the_motors_whatever_is_open_unless_they_are_off_for_certain(flown):
    said = flown("""
      await press("Escape");
      said.plain = taken();
      said.open = await opened();
      await press("Escape");
      said.settings = [taken(), set.hidden];
      await press("?");
      said.help = helping();
      await press("Escape");
      said.helped = [taken(), helping()];
      // Its answers stay away: nobody knows whether the motors run.
      await opened();
      answers = false;
      await wait(1300);
      await press("Escape");
      said.silent = [taken(), set.hidden];
      answers = true;
      await wait(300);
      // A start was asked for a moment ago, and what the station says is from before it.
      await hold(" ");
      said.start = taken();
      await opened();
      await press("Escape");
      said.begins = [taken(), set.hidden];
      await wait(4000);
      await opened();
      Object.assign(station, {motors: true, state: "hovering", can: ["stop", "land"]});
      await wait(300);
      said.air = set.hidden;
      said.reopened = await opened();
      await press("Escape");
      said.stops = taken();
    """)
    assert said["plain"] == ["stop"], "with nothing open it is always sent"
    assert said["open"] and said["help"]
    assert said["settings"] == [[], True], "it shuts the settings, and the drone stays ready"
    assert said["helped"] == [[], False]
    assert said["silent"] == [["stop"], True]
    assert said["start"] == ["start"]
    assert said["begins"] == [["stop"], True]
    assert said["air"] is True, "nothing hides the stop in the air"
    assert said["reopened"] is False
    assert said["stops"] == ["stop"]


def test_nothing_starts_under_what_is_open_or_by_a_key_that_was_held_before(flown):
    said = flown("""
      await opened();
      await hold(" ");
      await press("r");
      said.settings = taken();
      await press("Escape");
      await press("?");
      await hold(" ");
      said.help = [taken(), helping()];
      // A key that is held repeats itself. It was pressed for something else.
      for (let i = 0; i < 20; i++) { key("keydown", " ", {repeat: true}); await wait(100); }
      said.repeats = taken();
      await press(" ");
      said.short = taken();
      await hold(" ");
      said.held = taken();
      Object.assign(station, {motors: true, state: "hovering", can: ["stop", "land"]});
      await wait(300);
      await press("r"); await press("Enter"); await press("?"); await press("l");
      said.air = [taken(), helping()];
    """)
    assert said["settings"] == []
    assert said["help"] == [[], False]
    assert said["repeats"] == said["short"] == []
    assert said["held"] == ["start"]
    assert said["air"] == [["room", "land"], False]
