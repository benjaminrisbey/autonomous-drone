"""Where the drones that live.py shows fly: a program of their own, next to the one that draws.

Python does one thing at a time. In a single program the drones and the pictures would keep each
other waiting, and both would be several times slower.
"""

import os
import signal
import threading
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context, parent_process
from typing import Concatenate

import numpy as np
import torch

from air65.training.history import Copy

from .aboard import Picture
from .crowd import RaceMoment
from .grounds import Grounds, Place

_ours: list[Grounds] = []  # one, if this is the program where they fly


def _begin(make: Callable[[], Grounds]) -> None:
    """The first thing that is done where they fly."""
    torch.set_grad_enabled(False)
    _ours[:] = [make()]
    if window := parent_process():
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the window, which ends both
        threading.Thread(target=_leave_after, args=(window.join,), daemon=True).start()


def _leave_after(ends: Callable[[], None]) -> None:
    """If the window is gone without a word, nobody else would ever stop the drones."""
    ends()
    os._exit(1)


def _do[**P, T](what: Callable[Concatenate[Grounds, P], T], *args: P.args, **more: P.kwargs) -> T:
    return what(_ours[0], *args, **more)


class Airfield:
    """Everything here is done one thing after the other, in the order it was asked for. The answers
    come when they are ready, so that whoever asks can go on meanwhile."""

    def __init__(self, make: Callable[[], Grounds]) -> None:
        """`make` says what there is to fly on. It is called where they fly."""
        # A copy of this program couldn't use the graphics card, so it is a fresh one.
        self.pilots = ProcessPoolExecutor(1, get_context("spawn"), _begin, (make,))

    def go(self, choice: str, number: int, copy: Copy) -> Future[Place]:
        return self.pilots.submit(_do, Grounds.go, choice, number, copy)

    def fly(self) -> Future[list[RaceMoment]]:
        return self.pilots.submit(_do, Grounds.fly)

    def fly_like(self, copy: Copy) -> Future[None]:
        return self.pilots.submit(_do, Grounds.fly_like, copy)

    def look(self, drone: int, flying: np.ndarray) -> Future[tuple[Picture, float]]:
        return self.pilots.submit(_do, Grounds.look, drone, flying)

    def close(self) -> None:
        self.pilots.shutdown(cancel_futures=True)
