"""Fly, drawn by the page's own code from what a station answers through a whole flight."""

import copy
import json
import re
import time
from typing import Any

import pytest

from air65.dashboard.words import clean
from air65.station import station as st
from air65.station.station import SLOW, Choice, Station
from air65.tracks import layouts
from drawn import NODE, answer, faults

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

DRAWS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {fly, free, heads, keys, menu, there, tracks} = await load("fly-screen");
const {Lately} = await load("lately"), {picker} = await load("track-picker");
const {groups} = await load("tracks");
const models = Object.entries(JSON.parse(readFileSync(given, "utf8")));
const MENUS = ["plan", "pilot", "battery", "limits", "more"];
// Every season of the tracks, one after the other, as the site's one picker shows them for Fly.
const chosen = model => model.wish.track ?? model.scene.choice?.track;
const season = (model, at) => picker({all: there(model), chosen: chosen(model),
  at: {mark: "", season: at, find: ""}, ...tracks(model)});
const all = model => groups(there(model)).map(([at]) => season(model, at)).join("");
// The menus can't be opened before the station has answered.
const drawn = models.map(([name, told]) => {
  const model = {...told, lately: new Lately()};
  if (model.state) model.lately.note(model.state);
  const menus = model.state ? MENUS.map(one => menu({...model, menu: one}, free(model))) : [];
  const {facts, chips} = heads(model);
  const choice = model.state ? all(model) || season(model, "") : "";
  return [name, [fly(model), keys(model), facts + chips, choice, ...menus]];
});
console.log(JSON.stringify(Object.fromEntries(drawn)));
"""
PROGRAM = {"up": True, "port": 8770, "starting": False, "ending": False, "trouble": ""}


def model(state: Any, scene: Any, here: bool = True, **more: Any) -> dict[str, Any]:
    """What fly.js holds."""
    held = {"here": here, "station": PROGRAM, "state": state, "scene": scene, "gone": False}
    held |= {"held": 0, "wish": {}, "view": "camera", "from": "Round", "menu": ""}
    held |= {"tests": [], "tracks": {}}
    return copy.deepcopy(held | more)


def there_are(screen: str) -> list[str]:
    """The buttons of a screen that can be pressed."""
    return [one for one in re.findall(r"<button[^>]*>", screen) if " disabled" not in one]


def pressed(screen: str, mark: str) -> set[str]:
    """What those of one mark do."""
    found = (re.search(rf' data-{mark}="([\w-]+)"', button) for button in there_are(screen))
    return {one[1] for one in found if one}


def flown(folder, choice: Choice) -> dict[str, dict[str, Any]]:
    """What the page holds in each state of a flight, by the state's name."""
    station = Station(choice, folder, None, simulate=True, real_time=False, needs_page=False)
    models: dict[str, dict[str, Any]] = {}
    station.start()
    try:
        end = time.monotonic() + 100
        while "over" not in models:
            assert time.monotonic() < end, list(models)
            view = station.look()
            name = "over" if view.get("ended") else view["state"]
            left = {check["name"] for check in view.get("checks") or [] if not check["ok"]}
            # Until the track is loaded nobody knows what flies: see "nothing loaded yet".
            # Not ready is kept as it was with only the room left to do, not from just after that.
            if station.version and (name != st.NOT_READY or "Room" in left):
                models[name] = model(view, station.scene | {"version": station.version})
            if view["state"] == st.NOT_READY and left == {"Room"}:
                station.order("room")
            elif view["state"] == st.READY:
                station.order("start")
            time.sleep(0.02)
    finally:
        station.close()
    return models


# Each thing a station can say of its drone, as the page has a word for it, and the words.
SAID = """
import {pathToFileURL} from "node:url";

const {STATES, stated} = await import(pathToFileURL(`${process.argv[2]}/parts.js`).href);
console.log(JSON.stringify([STATES, stated("something new")]));
"""


def test_the_page_has_a_word_of_its_own_for_all_a_station_says_of_its_drone(tmp_path):
    """Fly's plate and the menu say one short word for it, such as "Looking" for "looking round".
    What the page has no word for, it says as the station does."""
    said = {st.GETTING_READY, st.NOT_READY, st.READY, st.TAKING_OFF, st.HOVERING, st.LOOKING}
    said |= {st.SLOW_LAP, st.RACING, st.FLYING_BACK, st.LANDING, st.LANDED, st.STOPPED}
    said |= {st.LINK_LOST, st.FAILED, *st.STATES.values()}
    words, new = answer(tmp_path, SAID)
    assert set(words) == said
    assert all(re.fullmatch(r"[A-Z][a-z]+( [a-z]+)?", word) for word, _ in words.values()), words
    assert new == ["Something new", "lilac"]


# What the page makes of a station that has said nothing for some time, asked for each of some
# cases: who looks, whether motors ran when it was last heard, whether the dashboard says it runs,
# and for how long it has been silent. And what a page shows, tenth of a second by tenth, of a
# station on the ground that ends while the dashboard is looked at every two seconds.
SILENCE = """
import {pathToFileURL} from "node:url";

const {leaves, silence} = await import(pathToFileURL(`${process.argv[2]}/fly-screen.js`).href);
const model = (here, motors, up) => ({here, state: {motors}, station: {up}});
const cases = JSON.parse(process.argv[3]);
const asked = cases.map(([here, motors, up, quiet, awake]) =>
  Object.values(silence(model(here, motors, up), quiet, awake ?? quiet)));
// The station ends at 0. The dashboard is looked at `late` ms after that, and says so then.
const ended = late => { const shown = [];
  for (let quiet = 0; quiet <= 4000; quiet += 100) {
    const {gone, forget} = silence(model(true, false, quiet < late), quiet);
    shown.push(gone ? "alarm" : forget ? "forgotten" : "");
    if (forget) break;
  }
  return shown; };
const none = silence({here: true, state: null, station: {up: false}}, 99999);
// What the page that ended it takes it for, as the dashboard says one thing of it after the other.
const off = {up: false, starting: false, ending: false, trouble: ""};
const let_go = [{...off, up: true}, {...off, ending: true}, {...off, starting: true}, off, null]
  .map(told => leaves(told).ending);
console.log(JSON.stringify({asked, none, let_go,
  ended: [100, 500, 1000, 2000, 2400, 3400].map(ended)}));
"""


def test_a_station_that_was_ended_is_forgotten_without_an_alarm(tmp_path):
    """A second page that is open on Fly said "No answer, the ground station is silent" for five
    seconds after a practice was ended from the first, and went on asking ten times a second."""
    here, away, flies, ground, up, down = True, False, True, False, True, False
    cases = [
        (here, flies, up, 1400),  # a drone in the air: said after a second and a half
        (here, flies, up, 1600),
        (away, flies, up, 5900),
        (away, flies, up, 6100),
        (here, flies, down, 6900),  # its station no longer runs: it stays said, the flight ends
        (here, flies, down, 7100),
        (here, ground, up, 3400),  # on the ground the dashboard has the time to say what is so
        (here, ground, up, 3600),
        (here, ground, down, 300),  # it has ended: forgotten at once
        (here, ground, down, 500),
        (away, ground, down, 1400),  # another device asks less often
        (away, ground, down, 1600),
        (away, ground, up, 6100),
        (here, ground, up, 60000, 200),  # a page that comes back into sight asks anew first
        (here, flies, up, 60000, 200),  # but says at once that a flight is not heard
    ]
    said = answer(tmp_path, SILENCE, json.dumps(cases))
    gone, forgotten, neither = [True, False], [False, True], [False, False]
    assert said["asked"] == [
        *(neither, gone, neither, gone, gone, forgotten),
        *(neither, gone, neither, forgotten, neither, forgotten, gone),
        *(neither, gone),
    ]
    assert said["none"] == {"gone": False, "forget": False}
    for shown in said["ended"]:
        assert shown[-1] == "forgotten" and "alarm" not in shown, shown
    assert [len(shown) for shown in said["ended"]] == [6, 6, 11, 21, 25, 35]
    # The page that ended it offers no start while any of it runs: the dashboard would start none.
    assert said["let_go"] == [True, True, True, False, False]


def test_no_state_of_a_flight_has_a_slip_in_it(tmp_path):
    (tmp_path / "logs").mkdir()
    models = flown(tmp_path / "logs", Choice(plan=SLOW))
    assert {st.READY, st.SLOW_LAP, "over"} <= set(models)
    flying = models[st.SLOW_LAP]
    afar: dict[str, dict[str, Any]] = {
        name: model | {"here": False} for name, model in models.items()
    }
    models |= {f"{name} practised afar": model for name, model in afar.items()}
    for name, seen in afar.items():
        real = copy.deepcopy(seen)
        real["scene"]["real"] = True
        models[f"{name} from afar"] = real
    # The station answers a moment before it has loaded the track and the pilot.
    early = flying["state"] | {"state": st.GETTING_READY, "motors": False}
    models["nothing loaded yet"] = model(early, {"version": 0})
    # It might be the real drone, so another device can order nothing then.
    models["nothing loaded yet, from afar"] = model(early, {"version": 0}, here=False)
    models["seen from above"] = flying | {"view": "track"}
    known = {told["name"]: told | {"title": title} for title, told in layouts.drawn().items()}
    models["the tracks are known"] = models[st.READY] | {"tracks": known}
    filed = {"key": "a/b.jsonl", "points": 92, "most": 100, "passed": True}
    models["over and filed"] = models["over"] | {"filed": filed, "flights": [filed]}
    models["deaf"] = flying | {"deaf": True}
    models["gone"] = flying | {"gone": True}
    models["starting"] = model(None, {})
    none = PROGRAM | {"up": False}
    models["off"] = model(None, {}, station=none)
    models["off from afar"] = model(None, {}, here=False, station=none)
    models["ended"] = model(None, {}, station=PROGRAM | {"up": False, "trouble": "<no> drone"})
    models["ending"] = model(None, {}, station=none | {"ending": True})
    given = tmp_path / "models.json"
    given.write_text(json.dumps(clean(models)), encoding="utf-8")
    drawn = answer(tmp_path, DRAWS, str(given))
    wrong = {name: [faults(part) for part in parts] for name, parts in drawn.items()}
    assert {
        (n, i): some for n, all_of in wrong.items() for i, some in enumerate(all_of) if some
    } == {}
    orders = {name: pressed("".join(parts), "order") for name, parts in drawn.items()}
    # In the air it can be landed and stopped, from Fly as from the bar on every other page, and
    # nothing else that a press does has to do with the drone.
    assert orders[st.SLOW_LAP] == {"stop", "land"}
    assert pressed(drawn[st.SLOW_LAP][1], "order") == {"stop", "land"}
    # The bar has them as Fly has them, Land over Stop, so that neither moves on another page.
    for part in drawn[st.SLOW_LAP][:2]:
        assert re.findall(r'data-order="(land|stop)"', part) == ["land", "stop"]
    assert 'class="acts-of"' in drawn[st.SLOW_LAP][0] and 'class="acts-of"' in drawn[st.SLOW_LAP][1]
    for mark in ("open", "laps", "plan", "policy", "step", "end"):
        assert pressed("".join(drawn[st.SLOW_LAP]), mark) <= {"battery"}, mark
    assert orders[st.NOT_READY] >= {"stop", "room"}
    assert orders[st.READY] == {"stop", "start"}
    assert orders["over"] == orders["over and filed"] == {"stop", "clear"}
    assert "Play it" in drawn["over and filed"][0] and "Play it" not in drawn["over"][0]
    assert orders["gone"] == {"stop"}
    # The station can be closed from the menu, also when it never gets as far as a track.
    for name in (st.READY, "nothing loaded yet"):
        assert pressed(drawn[name][-1], "end") == {"station"}, name
    # From another device all of that can be done to a stand-in, and nothing to the real drone.
    for name in models:
        if name.endswith("practised afar"):
            assert orders[name] == orders[name.removesuffix(" practised afar")], name
        elif name.endswith("afar") and name != "off from afar":
            whole = "".join(drawn[name][:3])
            # But for what the large picture shows, which is only looked at.
            for button in there_are(whole):
                assert " data-view=" in button or " data-from=" in button, (name, button)
            assert "<select" not in whole and "<input" not in whole, name
    # Until it is in the air, all that a flight is chosen by is a press away.
    assert pressed(drawn[st.READY][0], "open") == {"tracks", "plan", "battery", "more", "limits"}
    plan, _, _, limits, more = drawn[st.READY][4:]
    assert pressed(plan, "plan") == {"hover", "slow", "race"}
    assert {"behind_m", "start"} <= pressed(limits, "step") and pressed(more, "end") == {"station"}
    # Every track is offered, whether anything is known of it or not, and the one it has is marked.
    for name in ("the tracks are known", st.READY):
        offered = re.findall(r'data-track="([^"]+)" aria-pressed="(\w+)"', drawn[name][3])
        assert sorted(track for track, _ in offered) == sorted(layouts.names()), name
        assert [track for track, on in offered if on == "true"] == ["track1"], name
    # Each of the two pictures is there whatever the large one shows, and so are the gates.
    for name, large, small in (
        ("seen from above", "track", "camera"),
        (st.SLOW_LAP, "camera", "track"),
    ):
        assert f'data-own="{large}" data-room="large"' in drawn[name][0]
        assert f'data-own="{small}" data-room="small"' in drawn[name][0]
        assert 'class="arrows' in drawn[name][0]
    assert "&lt;no&gt; drone" in drawn["ended"][0]
    starts = {name: re.findall(r'data-start="([\w-]+)"', drawn[name][0]) for name in drawn}
    assert starts["ended"] == starts["off"] == ["drone", "stand-in"]
    assert starts["off from afar"] == ["stand-in"]
    # While one that was let go still ends, none can be started: a press would be lost.
    assert "The ground station is ending" in drawn["ending"][0]
    assert pressed(drawn["ending"][0], "start") == set()
    assert pressed(drawn["off"][0], "start") == {"drone", "stand-in"}
    assert "is ending" not in drawn["off"][0] + drawn["starting"][0]
    assert pressed(drawn["starting"][0], "start") == set()
