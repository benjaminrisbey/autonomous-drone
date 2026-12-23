"""Where the trained networks are kept."""

from pathlib import Path

SAVED = Path(__file__).parents[2] / "policies"
DETECTOR = SAVED / "detector.pt"
