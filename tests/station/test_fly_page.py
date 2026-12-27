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
const {fly, keys, screens, settings} = await import(pathToFileURL(`${page}/fly-screen.js`).href);
const models = Object.entries(JSON.parse(readFileSync(given, "utf8")));
// The settings can't be opened before the station has answered.
const set = model => model.state ? settings(model) : "";
const menu = model => screens(model) + keys(model);
const drawn = models.map(([name, model]) => [name, [fly(model), menu(model), set(model)]]);
console.log(JSON.stringify(Object.fromEntries(drawn)));
"""
PROGRAM = {"up": True, "port": 8770, "starting": False, "trouble": ""}


def model(state: Any, scene: Any, here: bool = True, **more: Any) -> dict[str, Any]:
    """What fly.js holds."""
    held = {"here": here, "station": PROGRAM, "state": state, "scene": scene, "gone": False}
    held |= {"held": 0, "wish": {}, "past": None, "set": False, "says": "", "copied": False}
    return copy.deepcopy(held | {"sent": False} | more)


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
            # Until the track is loaded nobody knows what flies: see "nothing loaded yet".
            if station.version:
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


def test_no_state_of_a_flight_has_a_slip_in_it(tmp_path):
    (tmp_path / "logs").mkdir()
    models = flown(tmp_path / "logs", Choice(plan=SLOW))
    assert {st.READY, st.SLOW_LAP, "over", "past"} <= set(models)
    flying = models[st.SLOW_LAP]
    afar: dict[str, dict[str, Any]] = {
        name: model | {"here": False} for name, model in models.items()
    }
    models |= {f"{name} practised afar": model for name, model in afar.items()}
    for name, seen in afar.items():
        if name != "past":  # that a page can't open there
            real = copy.deepcopy(seen)
            real["scene"]["real"] = True
            models[f"{name} from afar"] = real
    # The station answers a moment before it has loaded the track and the pilot.
    early = flying["state"] | {"state": st.GETTING_READY}
    models["nothing loaded yet"] = model(early, {"version": 0})
    # It might be the real drone, so another device can order nothing then.
    models["nothing loaded yet, from afar"] = model(early, {"version": 0}, here=False)
    models["seen from above"] = flying | {"view": "track"}
    known = {told["name"]: told | {"title": title} for title, told in layouts.drawn().items()}
    offers = {"picking": True, "sift": {"maker": "", "season": 0}}
    models["a track is chosen"] = models[st.READY] | offers | {"tracks": known}
    models["and nothing is known of any"] = models[st.READY] | offers | {"tracks": {}}
    models["gone"] = flying | {"gone": True}
    models["starting"] = model(None, {})
    none = PROGRAM | {"up": False}
    models["off"] = model(None, {}, station=none)
    models["off from afar"] = model(None, {}, here=False, station=none)
    models["ended"] = model(None, {}, station=PROGRAM | {"up": False, "trouble": "<no> drone"})
    given = tmp_path / "models.json"
    given.write_text(json.dumps(clean(models)), encoding="utf-8")
    drawn = answer(tmp_path, DRAWS, str(given))
    wrong = {name: [faults(part) for part in parts] for name, parts in drawn.items()}
    assert {name: found for name, found in wrong.items() if any(found)} == {}
    orders = {
        name: set(re.findall(r'<button class="[^"]*" data-order="([\w-]+)">', "".join(parts)))
        for name, parts in drawn.items()
    }
    # In the air it can be landed and stopped, from Fly as from the bar in Training.
    assert orders[st.SLOW_LAP] == {"stop", "land"}
    assert 'data-order="stop"' in drawn[st.SLOW_LAP][1]
    assert orders[st.NOT_READY] >= {"stop", "room"}
    assert orders[st.READY] == {"stop", "start"}
    assert orders["over"] == orders["past"] | {"clear"}
    assert orders["gone"] == {"stop"}
    # The station can be closed from the settings, also when it never gets as far as a track.
    for name in (st.READY, "nothing loaded yet"):
        assert drawn[name][2].count('data-end="station"') == 1, name
    assert 'data-use="these"' in drawn[st.READY][2]
    assert 'data-use="these"' not in drawn["nothing loaded yet"][2]
    # From another device all of that can be done to a stand-in, and nothing to the real drone.
    for name in models:
        if name.endswith("practised afar"):
            assert orders[name] == orders[name.removesuffix(" practised afar")], name
        elif name.endswith("afar") and name != "off from afar":
            fly, menu, _ = drawn[name]
            # But for what the large picture shows, which is only looked at.
            fly = re.sub(r"<button[^>]* data-view=.*?</button>", "", fly)
            assert "<button" not in fly + menu, name
            assert "<select" not in fly, name
    # Every track is offered, whether anything is known of it or not, and the one it has is marked.
    for name in ("a track is chosen", "and nothing is known of any"):
        offered = re.findall(r'data-track="([^"]+)" class="(on)?"', drawn[name][0])
        assert sorted(track for track, _ in offered) == sorted(layouts.names()), name
        assert [track for track, on in offered if on] == ["track1"], name
    assert 'data-track="' not in drawn[st.READY][0]
    # The gates are under the large picture whatever it shows.
    track = drawn["seen from above"][0]
    camera = drawn[st.SLOW_LAP][0]
    assert 'id="picture"' in camera and "Its own estimate" not in camera
    assert 'id="picture"' not in track and "Its own estimate" in track
    assert 'class="f-gates"' in camera and 'class="f-gates"' in track
    assert "&lt;no&gt; drone" in drawn["ended"][0]
    starts = {name: re.findall(r'data-start="([\w-]+)"', drawn[name][0]) for name in drawn}
    assert starts["ended"] == starts["off"] == ["drone", "stand-in"]
    assert starts["off from afar"] == ["stand-in"]
