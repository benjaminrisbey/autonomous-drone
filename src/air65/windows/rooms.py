"""The scanned rooms that the playback window can put round any flight. Nothing is drawn here.

They are the files that `air65 rooms` makes. They are large, so only what is looked at is read.
Most are photos on a box. A file in the folder deep beside them can have the same rooms again, by
the same names, with an estimate of how far away everything is."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from air65.vision.real_rooms import RealRooms

KEPT = "rooms"  # in a folder of runs: where the files of rooms are
DEEP = "rooms/deep"  # and those of the same rooms with depth
SMALL = 3  # pixels of a panorama, each way, become one of its small picture
GAIN = 0.8  # of the light before it is developed, as best_film.py has it
LARGEST = 4.0  # times as large as it is, for a flight that needs more room
AIR = 1.15  # to the walls: how much farther away they are than anything flew
EYE_M = 0.6  # What is lower than this could only touch furniture, and the floor is always near.


@dataclass(frozen=True)
class Room:
    """One of the rooms in a file."""

    name: str
    path: Path
    place: int  # in that file

    @property
    def title(self) -> str:
        return self.name.replace("_", " ").capitalize()


@dataclass(frozen=True)
class Scan:
    """What is seen from one spot in a room: light (h, w, 3), and one over how far it is (h, w)."""

    light: np.ndarray
    near: np.ndarray
    height_m: float  # of the spot above the floor


def rooms(folders: list[Path], kept: str = KEPT) -> list[Room]:
    """Every room beside the runs in these folders, by name."""
    found: dict[str, Room] = {}
    for path in sorted(path for folder in folders for path in folder.glob(f"{kept}/*.pt")):
        for i, name in enumerate(_file(path)["names"]):
            found.setdefault(name, Room(name, path.resolve(), i))
    return sorted(found.values(), key=lambda room: room.name)


def _file(path: Path) -> dict[str, Any]:
    """Its numbers stay on the disk until they are used."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def scan(room: Room) -> Scan:
    told = _file(room.path)
    light, near = (told[name][room.place].float().numpy() for name in ("light", "near"))
    return Scan(light, near, float(told["height_m"][room.place]))


def real(room: Room) -> RealRooms:
    """The same as the simulator's camera needs it."""
    told, one = _file(room.path), slice(room.place, room.place + 1)
    parts = ("light", "near", "height_m", "free_m", "shade")
    return RealRooms((room.name,), *(told[part][one].clone() for part in parts))


def small(room: Room) -> np.ndarray:
    """A picture for a list, (high, wide, 3) bytes: what is ahead, from one side to the other."""
    light = _file(room.path)["light"][room.place]
    high, wide = light.shape[:2]
    ahead = light[high // 5 : high - high // 5, wide // 4 : wide - wide // 4].float()
    x = GAIN * functional.avg_pool2d(ahead.permute(2, 0, 1), SMALL).permute(1, 2, 0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)  # as best_film.py develops it
    return (255 * x.clamp(0, 1) ** (1 / 2.2)).round().byte().numpy().copy()


def stand(room: Scan, flown: np.ndarray, track: np.ndarray) -> tuple[np.ndarray, float]:
    """Where to put the spot that a room was scanned from, and how many times as large to draw it,
    so that a flight and its track, (k, 3) and (p, 3) in the simulator's axes, are inside."""
    every = np.concatenate((flown, track))
    core = track if len(track) else flown
    middle = (core.min(0) + core.max(0)) / 2
    size = 1.0
    while True:
        spot = np.array([middle[0], middle[1], -room.height_m * size])
        way = np.minimum(every, (np.inf, np.inf, -EYE_M)) - spot
        far = np.linalg.norm(way, axis=1)
        rows, columns = room.near.shape
        down = np.arcsin(np.clip(way[:, 2] / np.maximum(far, 1e-6), -1, 1))
        row = np.clip(((down / math.pi + 0.5) * rows).astype(int), 0, rows - 1)
        across = np.arctan2(way[:, 1], way[:, 0]) / (2 * math.pi) + 0.5
        column = (across * columns).astype(int) % columns
        # A wall is size / near away.
        if size >= LARGEST or (AIR * far * room.near[row, column]).max() <= size:
            return spot, size
        size = min(1.1 * size, LARGEST)
