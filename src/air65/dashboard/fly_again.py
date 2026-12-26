"""Flies a finished pilot again on the processor, as its training's own test flew it.

    air65 fly-again places runs/sure10.pt track1 places.json
    air65 fly-again replay runs/sure10.pt track1 replay.html

The dashboard starts this when a screen asks for a flight. `places` flies the pilot's test again
and keeps where each drone ended. `replay` writes a page that replays a few drones. Both use the
settings that the training saved beside its pilot. They fly at low priority and never use the
graphics card. While it flies, `places` prints how far it is: a share from 0 to 1 on each line.
"""

import argparse
import contextlib
import json
import os
import sys
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch

from air65.navigation.eyes import Draw
from air65.navigation.joint_sight import JointSight
from air65.pilots.options import tuned
from air65.pilots.real import Conditions
from air65.tracks.circuit import load
from air65.tracks.layouts import about, names
from air65.trials.places import fly
from air65.trials.racers import Given, Racers
from air65.trials.replay import replay

from . import saved
from .jobs import KINDS

NICE = 15  # of 19: it gives way to everything else on the machine
THREADS = 8
PLACES_DRONES, REPLAY_DRONES = 400, 8
LAPS, REPLAY_S = 10, 25.0


def like_its_test(settings: dict[str, Any]) -> Given:
    """What racers are given to fly a pilot as train_circuit.py tests it, from the settings its
    training saved, each by its name as lessons.flat() gives them. The device is not among them."""
    conditions: dict[str, Any] = {  # as they were saved: Conditions says if it knows no such name
        name.removeprefix("conditions."): tuple(value) if isinstance(value, list) else value
        for name, value in settings.items()
        if name.startswith("conditions.")
    }
    flight = Given(Conditions(**conditions), drone=tuned(settings.get("tune", "simulator")))
    if settings.get("by_camera"):
        flight = replace(flight, link=partial(JointSight, draw=Draw.NONE))
    return flight


class NotFlownError(ValueError):
    """Why a saved pilot cannot be flown again as its own test flew it."""


def flight_of(pilot: Path) -> Given:
    """How to fly a saved pilot as its own test did, but on the processor. Raises NotFlownError if
    its training's settings are not beside it, or name something this version of the simulator
    does not know."""
    progress = saved.progress(pilot.with_suffix(".progress"))
    if progress is None or "circuits" not in progress.settings:
        raise NotFlownError(f"{pilot.stem} has no saved settings of a race round pipes beside it")
    try:
        return replace(like_its_test(progress.settings), device="cpu")
    except (TypeError, ValueError, OSError) as error:
        raise NotFlownError(
            f"the settings of {pilot.stem} cannot be flown here: {error}"
        ) from error


def places(
    pilot: Path, circuit: str, drones: int = PLACES_DRONES, laps: int = LAPS
) -> dict[str, Any]:
    """The pilot's test flown again, with how many drones crashed on the way to each gate."""
    began = time.monotonic()
    racers = Racers(pilot, load([circuit]), drones, flight_of(pilot))
    flown = fly(racers, laps, heard=lambda share: print(f"{share:.3f}", flush=True))
    crashed = sum(ending.crashed for ending in flown.endings)
    return {
        "circuit": circuit,
        "drones": flown.drones,
        "laps": flown.laps,
        "finished": flown.finished,
        "crashed": crashed,
        "gave_up": len(flown.endings) - crashed,
        "gates": flown.crashes_at(about(circuit)["gates"]),
        "endings": [asdict(ending) for ending in flown.endings],
        "took_s": round(time.monotonic() - began, 1),
    }


def replayed(
    pilot: Path, circuit: str, drones: int = REPLAY_DRONES, seconds: float = REPLAY_S
) -> str:
    """A page that replays the pilot flying a few drones."""
    return replay([pilot], circuit, drones, seconds, given=flight_of(pilot))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=sorted(KINDS))
    parser.add_argument("pilot", type=Path)
    parser.add_argument("circuit", choices=names())
    parser.add_argument("out", type=Path)
    parser.add_argument("--drones", type=int)
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before anything asks for the card
    with contextlib.suppress(AttributeError):  # Windows has no nice()
        os.nice(NICE)
    torch.set_num_threads(args.threads)
    try:
        if args.kind == "places":
            made = json.dumps(places(args.pilot, args.circuit, args.drones or PLACES_DRONES))
        else:
            made = replayed(args.pilot, args.circuit, args.drones or REPLAY_DRONES)
    except NotFlownError as error:
        sys.exit(str(error))  # in one line: a screen shows it as why the flight failed
    # Written beside it first, so that the file is never there half made.
    part = args.out.with_name(args.out.name + ".part")
    part.write_text(made, encoding="utf-8")
    part.replace(args.out)


if __name__ == "__main__":
    main()
