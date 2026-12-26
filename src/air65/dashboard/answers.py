"""Answers that take a while to work out, for many who ask at once.

Each request has a thread of its own, and all of them share one Python. Worked out side by side,
such answers slow each other down and everything else the site is asked. So they are worked out one
after the other, the same one is given to all who ask for it meanwhile, and none is begun for a
browser that has gone, as when somebody loads a page again and again because it is slow.
"""

import select
import socket
import threading
import time
from collections.abc import Callable, Hashable

FRESH_S = 5.0  # for so long an answer is given again
KEPT = 4  # answers, each of some megabytes


class Answers:
    """Works out one answer at a time."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._working = clock, threading.Lock()
        self._kept: dict[Hashable, tuple[float, bytes]] = {}

    def one(
        self, name: Hashable, work_out: Callable[[], bytes], gone: Callable[[], bool]
    ) -> bytes | None:
        """The answer of that name, or None if whoever asked had gone when it was their turn."""
        with self._working:
            if gone():
                return None
            now = self._clock()
            self._kept = {
                known: kept for known, kept in self._kept.items() if now - kept[0] < FRESH_S
            }
            if name not in self._kept:
                answer = work_out()
                if len(self._kept) == KEPT:
                    del self._kept[next(iter(self._kept))]
                self._kept[name] = self._clock(), answer
            return self._kept[name][1]


def hung_up(line: socket.socket) -> bool:
    """Whether the other end has closed this connection. What it may have sent stays unread."""
    try:
        readable, _, _ = select.select([line], [], [], 0)
        return bool(readable) and not line.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True
