"""Fly, drawn by the page's own code from what a station answers through a whole flight."""

import copy
import json
import re
import time
from typing import Any

import pytest

from air65.dashboard.words import clean
from air65.station import station as st
from air65.station.station import PRACTICE, SLOW, Choice, Station
from drawn import NODE, answer, faults

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

DRAWS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {keys, screens} = await load("fly-screen"), {settings} = await load("fly-settings");
const {whole} = await load("fly-simple");
const models = Object.entries(JSON.parse(readFileSync(given, "utf8")));
// The settings can't be opened before the station has answered.
const set = model => model.state ? settings(model) : "";
const menu = model => screens(model) + keys(model);
const parts = model => [whole(model), menu(model), set(model)];
const all = models.map(([name, model]) => [name, {
  everything: parts({...model, simple: false}),
  simple: parts({...model, simple: true, past: null, more: true}),
}]);
const drawn = way => all.map(([name, ways]) => [name, ways[way]]);
const ways = ["everything", "simple"].map(way => [way, Object.fromEntries(drawn(way))]);
console.log(JSON.stringify(Object.fromEntries(ways)));
"""
PROGRAM = {"up": True, "port": 8770, "starting": False, "trouble": ""}


def model(state: Any, scene: Any, here: bool = True, **more: Any) -> dict[str, Any]:
    """What fly.js holds."""
    held = {"here": here, "station": PROGRAM, "state": state, "scene": scene, "gone": False}
    held |= {"held": 0, "wish": {}, "past": None, "set": False, "says": "", "copied": False}
    return copy.deepcopy(held | {"view": "", "first": "", "before": []} | more)


def flown(folder, choice: Choice) -> dict[str, dict[str, Any]]:
    """What the page holds in each state of a flight, by the state's name, and with the logs."""
    station = Station(choice, folder, None, simulate=True, real_time=False, needs_page=False)
    models: dict[str, dict[str, Any]] = {}
    station.start()
    try:
        end = time.monotonic() + 100
        while "over" not in models:
            assert time.monotonic() < end, list(models)
            view = station.look()
            name = "over" if view.get("ended") else view["state"]
            models[name] = model(view, station.scene | {"version": station.version})
            if view["state"] == st.NOT_READY:
                station.order("room")
            elif view["state"] == st.READY:
                station.order("start")
            time.sleep(0.02)
        flights = station.flights()
        past = {"list": flights, "open": station.flight(flights[0]["name"])}
        models["past"] = models["over"] | {"past": past}
    finally:
        station.close()
    return models


def seen(track: str, folder) -> dict[str, dict[str, Any]]:
    """Every state that the page can be in, on that track, from here and from another device."""
    (folder / "logs").mkdir()
    models = flown(folder / "logs", Choice(track=track, plan=SLOW))
    assert {st.READY, st.SLOW_LAP, "over", "past"} <= set(models)
    flying = models[st.SLOW_LAP]
    afar: dict[str, dict[str, Any]] = {
        name: model | {"here": False} for name, model in models.items()
    }
    models |= {f"{name} practised afar": model for name, model in afar.items()}
    for name, one in afar.items():
        if name != "past":  # that a page can't open there
            real = copy.deepcopy(one)
            real["scene"]["real"] = True
            models[f"{name} from afar"] = real
    # The station answers a moment before it has loaded the track and the pilot.
    early = flying["state"] | {"state": st.GETTING_READY, "motors": False, "can": []}
    models["nothing loaded yet"] = model(early, {"version": 0})
    models["seen from above"] = flying | {"view": "track"}
    models["seen by camera"] = flying | {"view": "camera"}
    models["gone"] = flying | {"gone": True}
    models["deaf"] = flying | {"deaf": True}
    last = models["over"]["state"]["last"] | {"happened": "You pressed Esc."}
    stopped = models["over"]["state"] | {"state": "motors stopped", "last": last}
    models["stopped by hand"] = models["over"] | {"state": stopped}
    models["starting"] = model(None, {})
    none = PROGRAM | {"up": False}
    models["off"] = model(None, {}, station=none)
    models["off from afar"] = model(None, {}, here=False, station=none)
    models["ended"] = model(None, {}, station=PROGRAM | {"up": False, "trouble": "<no> drone"})
    return models


def drawn(models: dict[str, Any], folder) -> dict[str, dict[str, list[str]]]:
    """Fly, its part of the menu and its settings in each of these states, as somebody new sees
    them and with all there is."""
    given = folder / "models.json"
    given.write_text(json.dumps(clean(models)), encoding="utf-8")
    ways = answer(folder, DRAWS, str(given))
    for way, screens in ways.items():
        wrong = {name: [faults(part) for part in parts] for name, parts in screens.items()}
        assert {name: found for name, found in wrong.items() if any(found)} == {}, way
    return ways


def orders(screens: dict[str, list[str]]) -> dict[str, set[str]]:
    """What can be pressed in each state that the station is told."""
    button = r'<button class="[^"]*" data-order="([\w-]+)">'
    return {name: set(re.findall(button, "".join(parts))) for name, parts in screens.items()}


@pytest.mark.parametrize("track", ["track1", PRACTICE])
def test_every_state_of_a_flight_can_be_drawn_and_can_do_what_it_should(track, tmp_path):
    models = seen(track, tmp_path)
    ways = drawn(models, tmp_path)
    for way, screens in ways.items():
        can = orders(screens)
        # In the air it can be landed and stopped, from Fly as from the bar in Training.
        assert can[st.SLOW_LAP] == {"stop", "land"}, way
        assert 'data-order="stop"' in screens[st.SLOW_LAP][1], way
        assert can[st.NOT_READY] >= {"stop", "room"}, way
        assert can[st.READY] == {"stop", "start"}, way
        assert can["over"] == {"stop", "clear"}, way
        assert can["gone"] == {"stop"}, way
        # Whatever the state, there is something to stop the motors with.
        assert all("stop" in can[name] for name in models if name in can and not way_off(name))
        # The station can be closed from the settings, also when it never gets as far as a track.
        for name in (st.READY, "nothing loaded yet"):
            assert screens[name][2].count('data-end="station"') == 1, (way, name)
        assert "data-limit=" in screens[st.READY][2]
        assert "data-limit=" not in screens["nothing loaded yet"][2]
        # From another device all of that can be done to a stand-in, and nothing to the real drone.
        for name in models:
            if name.endswith("practised afar"):
                assert can[name] == can[name.removesuffix(" practised afar")], (way, name)
            elif name.endswith("afar") and name != "off from afar":
                fly, menu, _ = screens[name]
                # But for what the page shows, which is only looked at.
                fly = re.sub(r"<button[^>]* data-(view|shows|help)=.*?</button>", "", fly)
                assert "<button" not in fly + menu, (way, name)
                assert "<select" not in fly, (way, name)
        assert "&lt;no&gt; drone" in screens["ended"][0]
        starts = {name: re.findall(r'data-start="([\w-]+)"', screens[name][0]) for name in models}
        assert starts["ended"] == starts["off"] == ["stand-in", "drone"]
        assert starts["off from afar"] == ["stand-in"]
        # The settings would hide the stop, so they can't be opened in the air.
        assert 'data-open="settings" aria-expanded="false" disabled' in screens[st.SLOW_LAP][1]
        assert 'data-open="settings" aria-expanded="false">' in screens[st.READY][1]
    # The gates are under the large picture whatever it shows.
    track_seen = ways["everything"]["seen from above"][0]
    camera = ways["everything"][st.SLOW_LAP][0]
    assert 'id="picture"' in camera and "Where it believes it is" not in camera
    assert 'id="picture"' not in track_seen and "Where it believes it is" in track_seen
    assert 'class="f-gates"' in camera and 'class="f-gates"' in track_seen


def way_off(name: str) -> bool:
    """Whether nothing can be stopped there: no station runs, or it is another device's."""
    return name in ("starting", "off", "off from afar", "ended") or (
        name.endswith("from afar") and not name.endswith("practised afar")
    )


def says(screen: str) -> str:
    """The answer in the line at the top."""
    found = re.search(r'<b role="status">(.*?)</b>', screen)
    assert found
    return found[1]


def test_somebody_new_is_told_what_goes_on_and_what_to_do(tmp_path):
    models = seen("track1", tmp_path)
    real = copy.deepcopy(models[st.NOT_READY])
    real["scene"]["real"] = True
    for row in real["state"]["checks"]:
        if row["name"] in ("Drone", "Battery"):
            row |= {"ok": False, "waits": False, "fix": f"See to it: {row['name']}."}
    models["two things and the room"] = real
    new = {name: parts[0] for name, parts in drawn(models, tmp_path)["simple"].items()}
    told = {name: says(screen) for name, screen in new.items()}
    assert told["off"] == "Nothing is flying. Practise first?"
    assert told[st.NOT_READY] == "Is anybody near the track?"
    assert told["two things and the room"] == "Still missing: drone, battery and room"
    assert "See to it: Battery." in new["two things and the room"]
    assert told[st.READY] == "Ready. Hold Start for one second."
    assert told[st.SLOW_LAP] == "Flying a slow lap"
    assert told["over"].startswith("Landed")
    assert told["deaf"] == "Esc doesn't reach the drone now"
    assert told["gone"] == "The program that flies doesn't answer"
    # To have stopped it by hand is no fault, and is shown as none.
    assert told["stopped by hand"].startswith("You stopped it")
    assert '<section class="answer ">' in new["stopped by hand"]
    # A practice drone sends no pictures, so the track is shown until somebody chooses.
    assert 'id="picture"' not in new[st.SLOW_LAP]
    assert 'id="picture"' in new["seen by camera"]
    assert 'id="picture"' in new[f"{st.SLOW_LAP} from afar"]


def test_a_value_that_is_not_the_usual_one_says_so_and_can_be_put_back(tmp_path):
    station = Station(Choice(track="track1"), tmp_path, None, simulate=True, needs_page=False)
    station.start()
    try:
        end = time.monotonic() + 60
        while "choice" not in station.scene:
            assert time.monotonic() < end
            time.sleep(0.05)
        before = station.version
        station.order("choose", {"limits": {"unsure_s": 0.8}, "start_volts": 3.9})
        while station.version == before:  # though nothing that stands in the room has changed
            assert time.monotonic() < end
            time.sleep(0.05)
        scene: dict[str, Any] = station.scene | {"version": station.version}
        state = station.look() | {"can": ["choose"]}
    finally:
        station.close()
    assert scene["choice"]["limits"]["unsure_s"] == 0.8
    assert scene["usual"]["start_volts"] == 4.0
    assert len(scene["start"]) == 3
    usual = copy.deepcopy(scene)
    usual["choice"]["limits"]["unsure_s"] = scene["limits"]["unsure_s"]
    usual["choice"]["start_volts"] = 4.0
    # What was chosen a moment ago is shown before the station has it.
    wish = {"limits": {"unsure_s": scene["limits"]["unsure_s"]}, "start_volts": 4.0}
    models = {
        "changed": model(state, scene),
        "usual": model(state, usual),
        "wished": model(state, scene, wish=wish),
    }
    set_ = {name: parts[2] for name, parts in drawn(models, tmp_path)["simple"].items()}
    assert re.findall(r'data-usual="([\w-]+)"', set_["changed"]) == [
        "start_volts",
        "unsure_s",
        "all",
    ]
    assert "0.8 s is less careful than usual." in set_["changed"]
    for name in ("usual", "wished"):
        assert "data-usual" not in set_[name], name
