"""Where the trained networks and the model of the drone are kept."""

from pathlib import Path

SAVED = Path(__file__).parents[2] / "policies"
DETECTOR = SAVED / "detector.pt"
MODEL = Path(__file__).with_name("air65.glb")
