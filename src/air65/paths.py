"""Where the trained networks and the models of the drone are kept."""

from pathlib import Path

SAVED = Path(__file__).parents[2] / "policies"
DETECTOR = SAVED / "joints.pt"  # finds the coloured joints of pipes
# The Air65 in full, for web pages, and in few triangles, for the page "Flights". Both are made
# in Blender by model/air65.py.
MODEL = Path(__file__).with_name("assets") / "air65.glb"
SMALL_MODEL = MODEL.with_suffix(".npy")
