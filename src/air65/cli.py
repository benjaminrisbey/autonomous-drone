"""The air65 command: one name for each program here.

    air65                         lists them
    air65 dashboard               starts one
    air65 train-circuit --help    says what one takes

`python -m air65 dashboard` does the same. Every program is a file with a main(), and none is loaded
before it is asked for, as most take seconds to load.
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
    "fit": "air65.records.fit",
    "fly-again": "air65.dashboard.fly_again",
    "footage": "air65.records.footage",
    "logbook": "air65.dashboard.logbook",
    "marking": "air65.training.marking",
    "measuring": "air65.training.measuring",
    "modal": "air65.clusters.modal",
    "module": "air65.hardware.module",
    "motors": "air65.hardware.motors",
    "preflight": "air65.flight.preflight",
    "publish": "air65.dashboard.publish",
    "rates": "air65.hardware.rates",
    "rehearsal": "air65.flight.rehearsal",
    "remote": "air65.flight.remote",
    "rooms": "air65.training.rooms",
    "speed": "air65.physics.speed",
    "station": "air65.station.station",
    "store": "air65.records.store",
    "train-circuit": "air65.training.train_circuit",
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
    try:
        importlib.import_module(COMMANDS[name]).main()
    except KeyboardInterrupt:  # Ctrl-C is how a training is stopped, and no error
        sys.exit("stopped")
