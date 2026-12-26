"""The room that the page of flights shows round every flight. It is one, however many there are to
train in, and it is one file of this computer: `backdrop.pt` in a folder of runs. Without it a
flight is shown over a bare floor.

It is a file as `air65 rooms` makes them, of which the first room counts. To have another, put its
file there instead. Where the tracks stand in it is worked out, unless the file says so itself, as
the place.pt of a run that `air65 best-run` kept does.

The browser is given the picture of the room, how far away everything in it is, and what falls on
the pipes of its light.
"""

import json
import math
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from air65.records.footage import RAW, ffmpeg_with
from air65.tracks.circuit import load
from air65.tracks.layouts import names
from air65.vision.real_rooms import RealRooms, RealScene

from .best_run import track_of
from .ready import Backdrop

BACKDROP = "backdrop.pt"  # in a folder of runs
GAIN = 0.8  # of the light before it is developed, as best_film.py has it
HIGH, WIDE = 360, 720  # pieces of the room that the page draws, up and round
QUALITY = "3"  # of its picture: 2 is the best that ffmpeg makes, 31 the worst

BLOCK = 8  # pixels, each way, of which only the nearest counts when a track must fit
SIZES = (1.0, 1.15, 1.3)  # a room may be drawn this many times as large, or doors would look wrong
ASIDE, STEP_M, TURNS = 3, 0.5, 12  # how the tracks may be moved and turned in it
LOW_M = 0.25  # What is lower counts as this high, or the floor itself would be in the way.
DOUBT, SPARE_M = 1.03, 0.08  # how much farther than a place the next thing must be

SOFT, GLOSS = (32, 64), (90, 180)  # pixels of the light that falls on the pipes: high, wide
LAMP = 0.35  # rad round the brightest way that count as the lamp
LOWEST = math.sin(math.radians(25))  # A window lower than this throws shadows too long to be known.


@dataclass(frozen=True)
class Walls:
    """How near the nearest thing is in each direction from the spot of a room, coarsely."""

    near: np.ndarray  # (h / BLOCK, w / BLOCK), one over metres
    height_m: float  # of the spot above the floor


@dataclass(frozen=True)
class Stand:
    """How a room is put round the tracks."""

    spot: np.ndarray  # where it was scanned from: north, east, down
    turn: float  # rad
    size: float  # times as large as it is


def walls(near: torch.Tensor, height_m: float) -> Walls:
    return Walls(functional.max_pool2d(near.float()[None, None], BLOCK)[0, 0].numpy(), height_m)


def needed(track: dict[str, Any]) -> np.ndarray:
    """Every place (k, 3) of a track that a room must leave free: the pipes and the way round
    them."""
    ends = np.array(track["pipes"], dtype=float).reshape(-1, 2, 3)
    along = np.linspace(0, 1, 7)[:, None, None]
    pipes = ends[:, 0] + along * (ends[:, 1] - ends[:, 0])
    return np.concatenate((pipes.reshape(-1, 3), np.array(track["guide"]).reshape(-1, 3)))


def every_track() -> np.ndarray:
    """What all tracks together need."""
    return np.concatenate([needed(track_of(load([name]), name)) for name in names()])


def is_free(room: Walls, places: np.ndarray, at: Stand) -> bool:
    """Whether nothing of the room is in front of, or in, any of these places."""
    rows, columns = room.near.shape
    way = np.minimum(places, (np.inf, np.inf, -LOW_M)) - at.spot
    far = np.linalg.norm(way, axis=1)
    down = np.arcsin(np.clip(way[:, 2] / np.maximum(far, 1e-6), -1, 1))
    row = np.clip(((down / math.pi + 0.5) * rows).astype(int), 0, rows - 1)
    across = (np.arctan2(way[:, 1], way[:, 0]) - at.turn) / (2 * math.pi) + 0.5
    column = (across * columns).astype(int) % columns
    return bool(((DOUBT * far + SPARE_M) * room.near[row, column] <= at.size).all())


def fit(room: Walls, places: np.ndarray) -> Stand | None:
    """How the room can stand round these places so that they run into nothing in it, with its spot
    as near to their middle as can be. None if it can't."""
    middle = (places.min(0) + places.max(0)) / 2
    steps = np.arange(-ASIDE, ASIDE + 1) * STEP_M
    aside = sorted(((a, b) for a in steps for b in steps), key=lambda ab: math.hypot(*ab))
    for size in SIZES:
        for north, east in aside:
            spot = np.array([middle[0] + north, middle[1] + east, -room.height_m * size])
            for k in range(TURNS):
                at = Stand(spot, 2 * math.pi * k / TURNS, size)
                if is_free(room, places, at):
                    return at
    return None


def _stand(room: Walls, scene: dict[str, Any] | None) -> Stand:
    """As its file says, or else where all tracks fit in it. A room that is too small for them is
    still shown, as large as rooms are drawn."""
    if scene:
        return Stand(scene["spot"][0].numpy(), float(scene["turn"][0]), float(scene["size"][0]))
    places = every_track()
    middle, size = (places.min(0) + places.max(0)) / 2, SIZES[-1]
    most = Stand(np.array([*middle[:2], -room.height_m * size]), 0.0, size)
    return fit(room, places) or most


def scene(path: Path) -> RealScene:
    """The room in that file as the simulated camera sees it, standing as the page shows it."""
    kept = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    file, said = kept.get("rooms", kept), kept.get("scene")
    which = int(said["which"][0]) if said else 0
    parts = ("light", "near", "height_m", "free_m", "shade")
    room = RealRooms(
        (file["names"][which],), *(file[part][which : which + 1].float() for part in parts)
    )
    at = _stand(walls(room.near[0], float(room.height_m[0])), said)
    return RealScene(
        room,
        torch.zeros(1, dtype=torch.long),
        torch.tensor(at.spot, dtype=torch.float32)[None],
        torch.tensor([at.turn], dtype=torch.float32),
        torch.tensor([at.size], dtype=torch.float32),
    )


def corners(near: np.ndarray) -> np.ndarray:
    """One over how far away the room is at each corner of the pieces, (HIGH + 1, WIDE): the mean
    of the pixels that meet there, or edges would be jagged."""
    rows, columns = near.shape
    row, column = np.linspace(0, rows, HIGH + 1), np.arange(WIDE) * columns / WIDE
    above, below = (np.clip(row + shift, 0, rows - 1).astype(int) for shift in (-1, 0))
    left, right = ((column + shift).astype(int) % columns for shift in (-1, 0))
    return np.mean([near[np.ix_(r, c)] for r in (above, below) for c in (left, right)], axis=0)


def smaller(light: np.ndarray, high: int, wide: int) -> np.ndarray:
    """A panorama (h, w, 3) with fewer pixels, each the mean of those in it."""
    for axis, most in enumerate((high, wide)):
        there = light.shape[axis]
        size = min(most, there)
        begins = np.arange(size) * there // size
        many = np.diff([*begins, there]).reshape([-1 if i == axis else 1 for i in range(3)])
        light = np.add.reduceat(light, begins, axis=axis, dtype=np.float32) / many
    return light


def ways(high: int, wide: int) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel of a panorama is, (high, wide, 3) in the simulator's axes, and how much of
    all there is round the spot it has."""
    down = ((np.arange(high) + 0.5) / high - 0.5) * math.pi
    round_ = ((np.arange(wide) + 0.5) / wide - 0.5) * 2 * math.pi
    down, round_ = np.meshgrid(down, round_, indexing="ij")
    flat = np.cos(down)
    way = np.stack((flat * np.cos(round_), flat * np.sin(round_), np.sin(down)), -1)
    return way, flat * (math.pi / high) * (2 * math.pi / wide)


def soft(light: np.ndarray) -> np.ndarray:
    """What a white, dull surface sends back, by the way it faces: a small panorama of that."""
    light = smaller(light, *SOFT)
    way, part = ways(*light.shape[:2])
    way = way.reshape(-1, 3)
    falls = np.maximum(way @ way.T, 0.0) * part.reshape(-1) / math.pi
    return (falls @ light.reshape(-1, 3)).reshape(light.shape).astype(np.float32)


def lamp(light: np.ndarray) -> tuple[np.ndarray, float]:
    """The way to where most light comes from, in the simulator's axes, and its share of the light
    that falls on the floor."""
    grey = smaller(light, *SOFT).mean(-1)
    way, part = ways(*grey.shape)
    way, power = way.reshape(-1, 3), (grey * part).reshape(-1)
    within = way @ way.T > math.cos(LAMP)
    gathered = np.where(-way[:, 2] > LOWEST, within @ power, -1.0)
    here = within[gathered.argmax()]
    middle = (way * (power * here)[:, None]).sum(0)
    on_floor = power * np.maximum(-way[:, 2], 0.0)
    share = float((on_floor * here).sum() / max(on_floor.sum(), 1e-9))
    return middle / max(float(np.linalg.norm(middle)), 1e-9), share


def studio() -> np.ndarray:
    """Light for when there is no room: a wide lamp overhead, and a dark floor."""
    way, _ = ways(*GLOSS)
    up = -way[..., 2]
    grey = 0.28 + 0.5 * np.clip(up, 0, 1) + 2.2 * np.clip((up - 0.75) / 0.1, 0, 1)
    return np.repeat(grey[..., None], 3, -1).astype(np.float32)


def developed(light: np.ndarray) -> np.ndarray:
    """A picture (h, w, 3) of bytes, developed as best_film.py does it. The page can undo that."""
    x = GAIN * light
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return np.round(255 * np.clip(x, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def jpeg(pixels: np.ndarray, quality: str = QUALITY) -> bytes:
    high, wide = pixels.shape[:2]
    into = ("-q:v", quality, "-pix_fmt", "yuvj444p", "-f", "mjpeg", "pipe:1")
    command = ffmpeg_with(*RAW, "-s", f"{wide}x{high}", "-i", "pipe:0", *into)
    return subprocess.run(command, input=pixels.tobytes(), capture_output=True, check=True).stdout


def _shine(light: np.ndarray, turn: float) -> tuple[dict[str, Any], bytes]:
    """The light round the pipes: what is said of it, and its two panoramas."""
    way, share = lamp(light)
    c, s = math.cos(turn), math.sin(turn)
    way = (c * way[0] - s * way[1], s * way[0] + c * way[1], way[2])
    small = {"soft": soft(light), "gloss": smaller(light, *GLOSS)}
    said: dict[str, Any] = {name: list(part.shape[:2]) for name, part in small.items()}
    packed = (np.dstack((part, np.ones(part.shape[:2]))) for part in small.values())
    return (
        said | {"lamp": [*map(float, way), share]},
        b"".join(part.astype("<f2").tobytes() for part in packed),
    )


@lru_cache(maxsize=2)
def _made(path: Path | None, _changed: int) -> Backdrop:
    if path is None:
        said, numbers = _shine(studio(), 0.0)
        return Backdrop(json.dumps(said | {"name": None}).encode(), numbers, b"")
    kept = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    file, scene = kept.get("rooms", kept), kept.get("scene")
    which = int(scene["which"][0]) if scene else 0
    light, near = (file[name][which].float() for name in ("light", "near"))
    at = _stand(walls(near, float(file["height_m"][which])), scene)
    said, shine = _shine(light.numpy(), at.turn)
    pieces = corners(near.numpy())
    most = float(pieces.max())
    said |= {
        "name": file["names"][which].replace("_", " ").capitalize(),
        "spot": [round(float(x), 4) for x in at.spot],
        "turn": at.turn,
        "size": at.size,
        "pieces": [HIGH, WIDE],
        "most": most,  # what the largest of the numbers stands for, one over metres
    }
    numbers = np.round(pieces / most * 65535).astype("<u2").tobytes()
    return Backdrop(json.dumps(said).encode(), shine + numbers, jpeg(developed(light.numpy())))


def room_in(folders: Iterable[Path]) -> Path | None:
    """The file of the room, in the first of these folders that has one."""
    return next((path for folder in folders if (path := folder / BACKDROP).is_file()), None)


def backdrop(folders: Iterable[Path]) -> Backdrop:
    """The room beside the first of these folders that has one, or only light."""
    path = room_in(folders)
    return _made(path, path.stat().st_mtime_ns if path else 0)
