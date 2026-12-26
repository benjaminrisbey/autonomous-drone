"""Draws the pictures of a simulated flight afterwards, from its log.

Most simulated flights are flown without drawing what the camera sees, which takes far longer than
the flight. The log has where the drone was and which way it faced a hundred times a second, so the
same pictures can be drawn later. They are drawn in the room that the page of flights shows, on the
processor. The joints that the log says were found lie within a pixel of those in the pictures. Only
the noise of the radio link and the colours of the camera are others than they would have been.
"""

from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from air65.navigation.eyes import DRAWN_BADNESS, READOUT_S
from air65.vision.camera import Lens, View
from air65.vision.pipework import painted
from air65.vision.render import Renderer
from air65.vision.video import Settings, analog

from .backdrop import scene

AT_ONCE = 4  # pictures. Always as many, as it is compiled for that
THREADS = 8  # more hardly make it quicker
EXPOSURE_S = 0.004


@cache
def _renderer() -> Renderer:
    return Renderer()


def redrawn(told: dict[str, Any], room: Path) -> Iterator[np.ndarray]:
    """Each picture (HEIGHT, WIDTH, 3) that the network got in a flight, in turn. `told` is what
    logged_run.py says of it, and `room` the file of the room."""
    threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        yield from _drawn(told, room)
    finally:
        torch.set_num_threads(threads)


def _drawn(told: dict[str, Any], room: Path) -> Iterator[np.ndarray]:
    if not told["pictures"]:
        return
    random = torch.Generator().manual_seed(0)  # the same pictures each time
    all_of_one = torch.zeros(AT_ONCE, dtype=torch.long)
    pipes, joints = (
        torch.tensor(told["track"][name], dtype=torch.float32)[None] for name in ("pipes", "joints")
    )
    work = painted(pipes, joints, random).pick(all_of_one)
    camera = Settings.random(1, random)
    camera.text[:] = camera.edge[:] = False
    camera, around = camera.pick(all_of_one), scene(room).pick(all_of_one)
    lens, readout = Lens(**told["lens"]), torch.full((AT_ONCE,), READOUT_S)
    exposure = torch.full((AT_ONCE,), EXPOSURE_S)
    states: list[Tensor] = [
        torch.tensor(told["rows"][name], dtype=torch.float32)
        for name in ("position", "attitude", "velocity", "rate")
    ]
    taken = torch.tensor([picture["at"] for picture in told["pictures"]], dtype=torch.long)
    for some in taken.clamp(0, len(states[0]) - 1).split(AT_ONCE):
        full = torch.cat((some, some[-1:].expand(AT_ONCE - len(some))))
        view = View(*(state[full] for state in states), readout)
        light = _renderer().draw(around, work, view, lens, exposure, random)
        video = analog(light, random, DRAWN_BADNESS, camera)
        yield from (video[: len(some)] * 255).byte().permute(0, 2, 3, 1).numpy()
