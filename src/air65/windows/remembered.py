"""How the race window was left, kept from one time to the next in a small file of the user's."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def place() -> Path:
    """The file, where Linux keeps a user's settings."""
    settings = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return settings / "air65" / "window.json"


@dataclass
class Remembered:
    look: str = "thermal"  # or "light"
    heat: str = "Speed"  # the name of one of warmth.KINDS

    @classmethod
    def load(cls) -> "Remembered":
        """As it was left. What the file doesn't say, or says in some other way, is as at first."""
        new = cls()
        try:
            told = json.loads(place().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return new
        for name in asdict(new):
            if isinstance(told, dict) and isinstance(told.get(name), str):
                setattr(new, name, told[name])
        return new

    def save(self) -> None:
        """A window that can't keep this still works, so it only does what it can."""
        try:
            place().parent.mkdir(parents=True, exist_ok=True)
            place().write_text(json.dumps(asdict(self)) + "\n", encoding="utf-8")
        except OSError:
            return
