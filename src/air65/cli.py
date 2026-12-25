"""The air65 command: one name for each program here.

    air65                         lists them
    air65 live                    starts one
    air65 train-circuit --help    says what one takes

`python -m air65 live` does the same. Every program is a file with a main(), and none is loaded
before it is asked for: the windows need Raylib, and most of the rest takes seconds to load.
"""

import ast
import importlib
import re
import sys
from importlib.resources import files

# The file behind each name.
COMMANDS = {
    "best-run": "air65.trials.best_run",
    "clock-in-video": "air65.hardware.clock_in_video",
    "cluster": "air65.clusters.cluster",
    "cluster-job": "air65.clusters.cluster_job",
    "dashboard": "air65.dashboard.dashboard",
    "debrief": "air65.records.debrief",
    "detector-figures": "air65.training.detector_figures",
    "door": "air65.dashboard.door",
    "evaluate": "air65.trials.evaluate",
    "fit": "air65.records.fit",
    "flown": "air65.windows.flown",
    "fly-again": "air65.dashboard.fly_again",
    "footage": "air65.records.footage",
    "history": "air65.training.history",
    "live": "air65.windows.live",
    "logbook": "air65.dashboard.logbook",
    "marking": "air65.training.marking",
    "measuring": "air65.training.measuring",
    "modal": "air65.clusters.modal",
    "preflight": "air65.flight.preflight",
    "publish": "air65.dashboard.publish",
    "rates": "air65.hardware.rates",
    "realtime": "air65.trials.realtime",
    "rehearsal": "air65.flight.rehearsal",
    "remote": "air65.flight.remote",
    "replay": "air65.trials.replay",
    "rooms": "air65.training.rooms",
    "seeing": "air65.trials.seeing",
    "solo": "air65.windows.solo",
    "speed": "air65.physics.speed",
    "station": "air65.station.station",
    "store": "air65.records.store",
    "train": "air65.training.train",
    "train-circuit": "air65.training.train_circuit",
    "train-detector": "air65.training.train_detector",
    "train-joints": "air65.training.train_joints",
}


def source_of(module: str) -> str:
    """What a file of this package says, without loading it."""
    package, *folders, name = module.split(".")
    return files(package).joinpath(*folders, f"{name}.py").read_text(encoding="utf-8")


def about(module: str) -> str:
    """The first sentence of what a program says about itself."""
    told = " ".join((ast.get_docstring(ast.parse(source_of(module))) or "").split())
    return re.split(r"[.:](?:\s|$)", told, maxsplit=1)[0]


def listed() -> str:
    width = max(map(len, COMMANDS))
    lines = (f"  {name:{width}}  {about(module)}" for name, module in COMMANDS.items())
    return "\n".join(
        (
            "usage: air65 COMMAND [OPTIONS]",
            "",
            *lines,
            "",
            "air65 COMMAND --help says what one takes.",
        )
    )


def main() -> None:
    asked = sys.argv[1:]
    if not asked or asked[0] in ("-h", "--help"):
        print(listed())
        return
    name, options = asked[0], asked[1:]
    if name not in COMMANDS:
        sys.exit(f"air65 has no command called {name}.\n\n{listed()}")
    # Each program reads its options from here, and names itself by the first in its messages.
    sys.argv = [f"air65 {name}", *options]
    importlib.import_module(COMMANDS[name]).main()
