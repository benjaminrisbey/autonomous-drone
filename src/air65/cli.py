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
    "clock-in-video": "air65.clock_in_video",
    "debrief": "air65.debrief",
    "detector-figures": "air65.detector_figures",
    "evaluate": "air65.evaluate",
    "fit": "air65.fit",
    "flown": "air65.flown",
    "footage": "air65.footage",
    "history": "air65.history",
    "live": "air65.live",
    "marking": "air65.marking",
    "preflight": "air65.preflight",
    "rates": "air65.rates",
    "realtime": "air65.realtime",
    "rehearsal": "air65.rehearsal",
    "remote": "air65.remote",
    "replay": "air65.replay",
    "seeing": "air65.seeing",
    "solo": "air65.solo",
    "speed": "air65.speed",
    "train": "air65.train",
    "train-circuit": "air65.train_circuit",
    "train-detector": "air65.train_detector",
    "train-joints": "air65.train_joints",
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
