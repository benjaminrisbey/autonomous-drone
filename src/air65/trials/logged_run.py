"""Turns a flight log into what the page of flights plays: a real flight, one of the stand-in
or a simulated one, round a track of pipes.

A real drone's true place is known to nobody, so what is shown is where it believed it was, and how
sure it was of that. What its detector found in a picture can't be checked either: its joints are
all shown as found, with how many of them fit the track.
"""

from bisect import bisect_right
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch

from air65.navigation.eyes import READOUT_S
from air65.records.debrief import describe, of_laps
from air65.records.flightlog import GOING_ON, Flight, read
from air65.records.side import Side
from air65.tracks.circuit import load
from air65.tracks.circuit_race import LAPS_TIMED
from air65.vision.camera import Lens, View
from air65.vision.detector import SURE

from .best_run import FOUND, air_between, track_of

SIMULATED = ("stand-in", "simulated")  # flights in the simulator, by what their logs call it
DT = 0.01  # s, from one row to the next
TILTS = [x / 2 for x in range(2 * 20, 2 * 50 + 1)]  # degrees that a camera may look up
FEWEST_ASKED, MOST_ASKED = 100, 200  # pictures that are asked how far it did


def _rounded(rows: np.ndarray) -> list[Any]:
    return [[round(x, 4) for x in row] for row in rows.tolist()]


def _late_s(side: Side) -> float:
    """How far back what it believed in a frame was so: a pilot waits for the pictures of a
    moment before it makes up its mind about where it was then."""
    return side.flight.start["filter"]["wait"] * side.flight.start["stick_dt"]


def _laps(side: Side) -> tuple[list[float], list[float]]:
    """When each lap began, and how long they took. A lap runs from gate 1 to gate 1."""
    late = _late_s(side)
    crossings = [max(0.0, t - late) for t, gate in side.passes.values() if gate == 0]
    crossings = of_laps(crossings, side.flight)
    return crossings, [b - a for a, b in pairwise(crossings)]


def _best(laps: list[float]) -> tuple[float | None, list[int] | None]:
    """The quickest laps in a row, and the first and the last of them, from 1."""
    runs = [sum(laps[i : i + LAPS_TIMED]) for i in range(len(laps) - LAPS_TIMED + 1)]
    if not runs:
        return None, None
    first = runs.index(min(runs))
    return round(min(runs), 3), [first + 1, first + LAPS_TIMED]


def _pictures(side: Side) -> list[dict[str, Any]]:
    out = []
    for picture in side.pictures:
        taken = picture.get("taken")
        at = picture["t"] if taken is None else taken
        marks = [[round(c[0], 1), round(c[1], 1), FOUND] for c in picture["corners"] if c[4] > SURE]
        frames = (round(t / DT) for t in (at, picture["t"]))
        out.append(dict(zip(("at", "came"), frames, strict=True)))
        out[-1] |= {"marks": marks, "fitted": picture["fitted"]}
    return out


def lens_by(
    rows: dict[str, list[Any]], pictures: list[dict[str, Any]], joints: list[list[float]]
) -> Lens:
    """The lens, looking up as far as the joints that were found show. No log says how far, and with
    3 degrees too few a joint is 7 pixels off."""
    seen = [p for p in pictures if p["marks"] and p["at"] < len(rows["position"])]
    seen = seen[:: max(1, len(seen) // MOST_ASKED)]
    if len(seen) < FEWEST_ASKED:
        return Lens()
    at = [p["at"] for p in seen]
    state = (
        torch.tensor(np.array(rows[name])[at], dtype=torch.float32)
        for name in ("position", "attitude", "velocity", "rate")
    )
    view = View(*state, torch.full((len(at),), READOUT_S))
    places = torch.tensor(joints, dtype=torch.float32).expand(len(at), -1, 3)
    which = torch.tensor([i for i, p in enumerate(seen) for _ in p["marks"]])
    marks = torch.tensor([mark[:2] for p in seen for mark in p["marks"]])

    def off(tilt: float) -> float:
        spots = view.find(places, Lens(tilt_deg=tilt))[0]
        return float((spots[which] - marks[:, None]).norm(dim=-1).amin(1).median())

    return Lens(tilt_deg=min(TILTS, key=off))


def summary(path: Path) -> dict[str, Any]:
    """What a list says of a log. ValueError if it can't be played."""
    return _summary(Side(_round_pipes(path)))


def _round_pipes(path: Path) -> Flight:
    flight = read(path)
    if not flight.start.get("circuit"):
        raise ValueError(f"{path} is not of a flight round pipes")
    return flight


def _ending(side: Side) -> str:
    last = side.events[-1][1] if side.events else None
    return describe(last) if last and last["what"] not in GOING_ON else "no word of how"


def _ended(side: Side) -> dict[str, Any]:
    """What ended it, and what it flew into if that is known. The last word may be a second one
    about the same end, such as trouble with the video that was kept."""
    ends = [
        e for _, e in side.events if e["what"] not in GOING_ON or e["what"] == "end of recording"
    ]
    chosen = next((e for e in ends if e["what"].startswith(("crash", "landed"))), None)
    last = chosen or (ends[-1] if ends else {"what": ""})
    return {"what": last["what"], "into": last.get("into", "something")}


def _events(side: Side) -> list[tuple[float, str]]:
    """What was written down besides the flying itself, in words."""
    return [
        (round(t, 3), describe(e)) for t, e in side.events if e["what"] not in ("phase", "gate")
    ]


def _hall(start: dict[str, Any]) -> str | None:
    """Where it was really flown. A practice flight is in none: only pipes and a camera made up."""
    if said := start.get("hall"):
        return str(said)
    return "none, simulated" if start.get("source") in SIMULATED else None


def _home(side: Side) -> dict[str, Any] | None:
    """Where it stood, and was to land: on its mark, unless it found itself beside it."""
    found = [e for _, e in side.events if e["what"] == "home"]
    return {k: found[-1][k] for k in ("at", "facing")} if found else side.flight.start.get("home")


def _passed(side: Side) -> int:
    return max(side.passes, default=0)


def _summary(side: Side) -> dict[str, Any]:
    start = side.flight.start
    _, laps = _laps(side)
    policy = start.get("policy") or "none"
    plan = start.get("plan")
    track = track_of(load([start["circuit"]]), start["circuit"])
    slow = policy == "none"
    return {
        "source": side.name,
        "simulated": start.get("source") in SIMULATED,
        "pilot": policy if policy != "none" else f"none, a {plan}" if plan else "none",
        "track": track["title"],
        "seconds": round(side.end, 1),
        "slow": slow,  # laps of the careful pilot, the last of which no gate ends
        "laps": _passed(side) // len(track["middle"]) if slow else len(laps),
        "best_s": _best(laps)[0],
        "ended": _ending(side),
        "written": side.written.timestamp(),
    }


def _links(side: Side, times: np.ndarray) -> list[float] | None:
    """How good the drone said its radio link was at each time, %. None if it never said it."""
    said = [(r["t"], r["link"]) for r in side.flight.records if r["kind"] == "said" and "link" in r]
    if not said:
        return None
    at = [t for t, _ in said]
    return [said[max(bisect_right(at, t) - 1, 0)][1] for t in times.tolist()]


def told(path: Path) -> dict[str, Any]:
    """All that is known of a logged flight."""
    side = Side(_round_pipes(path))
    start, about = side.flight.start, _summary(side)
    circuits = load([start["circuit"]])
    if joints := start["filter"].get("joints"):  # where they were found to stand
        circuits = circuits.standing(torch.tensor([joints], dtype=torch.float32))
    times = np.arange(int(side.end / DT) + 1) * DT
    late = _late_s(side)
    moments = [side.at(t + late) for t in times]
    place = np.array([p for p, _ in moments])
    frames = [side.frames[side.frame(t)] for t in times]
    beliefs = [side.frames[side.frame(t + late)] for t in times]
    pictures, arrived = _pictures(side), [p["t"] for p in side.pictures]
    newest = [bisect_right(arrived, t + 1e-9) - 1 for t in times]
    crossings, laps = _laps(side)
    best_s, best_laps = _best(laps)
    rows: dict[str, list[Any]] = {
        "position": _rounded(place),
        "attitude": _rounded(np.array([q for _, q in moments])),
        "velocity": _rounded(np.array([f["velocity"] for f in beliefs])),
        "rate": _rounded(np.array([f["rate"] for f in beliefs])),
        "sticks": _rounded(np.array([f["sticks"] for f in frames])),
        "charge": [round(f["charge"], 4) for f in frames],
        "volts": [f["volts"] for f in frames],
        "gate": [f["next_gate"] for f in beliefs],
        "doubt": [f["doubt"] for f in beliefs],
        "phase": [f["phase"] for f in frames],
        "air": [
            round(x, 4)
            for x in air_between(
                torch.tensor(place, dtype=torch.float32), circuits.pipes, circuits.joints
            ).tolist()
        ],
        "picture": newest,
        "video_frames": [pictures[i]["came"] - pictures[i]["at"] if i >= 0 else 0 for i in newest],
    }
    if links := _links(side, times + late):
        rows["link"] = links
    track = track_of(circuits, start["circuit"])
    return about | {
        "kind": "log",
        "circuit": start["circuit"],
        "track": track,
        "best_s": best_s,
        "best_laps": best_laps,
        "laps": [round(lap, 3) for lap in laps],
        "crossings": [round(t, 3) for t in crossings],
        "crashed": side.ends_badly,
        "planned": start.get("laps") or 0,
        "passed": _passed(side),
        "ending": _ended(side),
        "home": _home(side),
        "events": _events(side),
        "hall": _hall(start),
        "blind_s": round(sum(until - since for since, until in side.without_video()), 2),
        "dt": DT,
        "lens": vars(lens_by(rows, pictures, track["joints"])),
        "rows": rows,
        "pictures": pictures,
    }
