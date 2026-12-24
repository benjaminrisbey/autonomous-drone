"""Fetches real rooms to draw pipes in, from 360-degree photos that are free for any use:

    air65 rooms

The photos are Poly Haven's, all CC0, and rooms.toml says which. They are about 900 MB, and stay in
runs/rooms/photos. What the detector's training needs of them comes beside that: learned.pt has the
rooms to learn from, and tested.pt those that are kept for testing.
"""

import argparse
import hashlib
import json
import math
import tomllib
import urllib.request
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from air65.vision.real_rooms import HIGH, WIDE, RealRooms, directions

LIST = Path(__file__).with_name("rooms.toml")
PARTS = ("learned", "tested")
FILES = "api.polyhaven.com/files/{}"
AGENT = {"User-Agent": "air65-rooms/1.0"}  # the service asks for some name
AT_ONCE = 3  # downloads
WORKERS = 8

# A photo doesn't say how far away anything is. So each room is taken for a box: the camera stood
# about this high, and the rest matters little, as the drone is never far from where it was.
CAMERA_M, CEILING_M, WALLS_M = 1.5, 3.0, 6.0


def listed(part: str) -> list[str]:
    """The names of the rooms that are for this: learned or tested."""
    kinds = tomllib.loads(LIST.read_text(encoding="utf-8")).values()
    return [name for kind in kinds for name in kind[part]]


def _get(address: str) -> bytes:
    with urllib.request.urlopen(
        urllib.request.Request(f"https://{address}", headers=AGENT), timeout=90
    ) as answer:
        return answer.read()


def fetch(name: str, photos: Path, get: Callable[[str], bytes] = _get) -> Path:
    """The photo of this room, 2,048 pixels wide, from the network unless it is there already."""
    path = photos / f"{name}.hdr"
    if not path.exists():
        told = json.loads(get(FILES.format(name)))["hdri"]["2k"]["hdr"]
        photo = get(told["url"].removeprefix("https://"))
        if hashlib.md5(photo, usedforsecurity=False).hexdigest() != told["md5"]:
            raise ValueError(f"the photo of {name} didn't arrive as it was sent")
        part = path.with_suffix(".part")
        part.write_bytes(photo)
        part.replace(path)
    return path


def read_hdr(path: Path) -> Tensor:
    """The light (h, w, 3) in a Radiance picture whose lines are packed the usual way."""
    head, _, body = path.read_bytes().partition(b"\n\n")
    size, _, packed = body.partition(b"\n")
    if not head.startswith(b"#?") or size.split()[::2] != [b"-Y", b"+X"]:
        raise ValueError(f"{path} isn't a picture that this can read")
    high, wide = (int(word) for word in size.split()[1::2])
    raw, at = np.empty((high, 4, wide), np.uint8), 0
    for line in raw:
        if packed[at : at + 4] != bytes((2, 2, wide >> 8, wide & 255)):
            raise ValueError(f"{path} isn't packed as this can read it")
        at += 4
        for colour in line:
            x = 0
            while x < wide:
                count = packed[at]
                if count > 128:  # so many of the next one
                    count -= 128
                    colour[x : x + count] = packed[at + 1]
                    at += 2
                else:
                    colour[x : x + count] = np.frombuffer(packed, np.uint8, count, at + 1)
                    at += 1 + count
                x += count
    red_green_blue, exponent = np.split(raw.transpose(0, 2, 1).astype(np.float32), [3], axis=2)
    return torch.from_numpy(red_green_blue * np.exp2(exponent - 136))


def box() -> Tensor:
    """How far the room that a photo is taken for is from the camera, in every direction."""
    way = directions()
    side = WALLS_M / way[..., :2].abs().amax(-1).clamp(min=1e-6)
    level = torch.where(way[..., 2] > 0, CAMERA_M, CEILING_M - CAMERA_M)
    return torch.minimum(side, level / way[..., 2].abs().clamp(min=1e-6))


def room(photo: Path) -> RealRooms:
    torch.set_num_threads(1)  # there are other processes for the rest
    light = F.interpolate(read_hdr(photo).permute(2, 0, 1)[None], (HIGH, WIDE), mode="area")
    return RealRooms.of(photo.stem, light[0].permute(1, 2, 0), box(), CAMERA_M)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--out", type=Path, default=Path("runs/rooms"))
    parser.add_argument("--photos", type=Path, help="where they are kept, if not in there")
    args = parser.parse_args()
    photos = args.photos or args.out / "photos"
    for folder in (args.out, photos):
        folder.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        names = listed(part)
        with ThreadPoolExecutor(AT_ONCE) as pool:
            paths = list(pool.map(partial(fetch, photos=photos), names))
        with ProcessPoolExecutor(WORKERS, get_context("spawn")) as pool:
            rooms = RealRooms.together(list(pool.map(room, paths)))
        rooms.save(args.out / f"{part}.pt")
        size = math.ceil((args.out / f"{part}.pt").stat().st_size / 1e6)
        print(f"{args.out / part}.pt: {len(rooms)} rooms, {size} MB", flush=True)


if __name__ == "__main__":
    main()
