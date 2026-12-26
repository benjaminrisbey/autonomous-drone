"""Flights that are ready to be shown: another computer has worked out all that the page of flights
asks for, and here it is only read. The site on the internet stands on a small server, so nothing
here needs torch, and little memory.

They lie in the folder `flights` of a folder of runs. LIST says of each what a list shows of it, and
beside it are all that is told of a flight, packed, and the sheets of its pictures. played.py in the
dashboard's folder writes them.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

READY = "flights"  # in a folder of runs
LIST = "flights.json"
ROOM = "backdrop.npz"  # in a folder of runs: the room round every flight
MOST_LOG = 64 << 20  # bytes: the drone's memory for logs has 16 MB
ONLY_SHOWS = "This site only shows what it was sent"
_KEY = re.compile(r"[0-9a-f]{16}")  # as Playable.key makes them


@dataclass(frozen=True)
class Backdrop:
    """A room as the page gets it."""

    told: bytes  # JSON: its name, where it stands, its lamp, and what the numbers are
    numbers: bytes
    picture: bytes  # a JPEG of all that is round the spot

    def save(self, to: Path) -> None:
        parts = {name: np.frombuffer(part, np.uint8) for name, part in vars(self).items()}
        with to.open("wb") as file:
            np.savez(file, allow_pickle=False, **parts)

    @classmethod
    def read(cls, path: Path) -> "Backdrop":
        with np.load(path) as kept:
            return cls(*(kept[name].tobytes() for name in ("told", "numbers", "picture")))


def body_of(key: str) -> str:
    """The name of the file with all that is told of a flight."""
    return f"{key}.json.gz"


def sheet_of(key: str, number: int) -> str:
    return f"{key}-{number}.jpg"


class Ready:
    """The flights that were sent to this computer, and the room they are shown in."""

    def __init__(self, runs: Path) -> None:
        self._folder, self._room = runs / READY, runs / ROOM

    def _told(self) -> dict[str, Any]:
        try:
            return json.loads((self._folder / LIST).read_text(encoding="utf-8"))
        except FileNotFoundError:  # nothing was sent yet
            return {"flights": [], "latest": None}

    def listed(self) -> list[dict[str, Any]]:
        return self._told()["flights"]

    def latest(self) -> dict[str, Any] | None:
        return self._told()["latest"]

    def flight(self, key: str) -> bytes:
        """All that is told of a flight, as packed JSON. FileNotFoundError if it isn't there."""
        return self._read(key, body_of(key))

    def sheet(self, key: str, number: int) -> bytes:
        return self._read(key, sheet_of(key, number))

    def _read(self, key: str, name: str) -> bytes:
        if not _KEY.fullmatch(key):  # no key can lead out of the folder
            raise FileNotFoundError(key)
        return (self._folder / name).read_bytes()

    def room(self) -> Backdrop:
        return Backdrop.read(self._room)

    def in_drive(self) -> dict[str, Any]:
        return {"why": ONLY_SHOWS, "signed_in": True}

    def fetch(self, _id: str) -> str:
        raise ValueError(ONLY_SHOWS)

    def open(self, _name: str, _data: bytes) -> str:
        raise ValueError(ONLY_SHOWS)
