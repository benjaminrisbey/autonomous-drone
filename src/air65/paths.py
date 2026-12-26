"""Where the trained networks and the models of the drone are kept, and how a file is written that
others read."""

import os
from pathlib import Path

SAVED = Path(__file__).parents[2] / "policies"
DETECTOR = SAVED / "joints.pt"  # finds the coloured joints of pipes
# The Air65 in full, for web pages, and in few triangles, for the page "Flights". Both are made
# in Blender by model/air65.py.
MODEL = Path(__file__).with_name("assets") / "air65.glb"
SMALL_MODEL = MODEL.with_suffix(".npy")


def write_whole(text: str, path: Path) -> None:
    """Whole or not at all, so that nobody reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")  # two programs may write it at once
    part.write_text(text, encoding="utf-8")
    part.replace(path)
