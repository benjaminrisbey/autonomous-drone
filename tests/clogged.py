"""A sending process whose port takes everything and passes nothing on while a file is there, as
Linux's driver for USB adapters does until 4096 bytes wait in it.

It has to be a module of its own, without torch, because that process imports it when it starts."""

import os
from collections import deque
from pathlib import Path

from air65.hardware import radio

CLOGS = "TEST_CLOGS_THE_PORT"  # the environment's name for that file


class Port:
    """Around a real one. It can't throw away what waits in it."""

    def __init__(self, port) -> None:
        self.port, self.waits, self.clogs = port, deque(), Path(os.environ[CLOGS])

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.port.close()

    @property
    def in_waiting(self) -> int:
        return self.port.in_waiting

    @property
    def out_waiting(self) -> int:
        while self.waits and not self.clogs.exists():
            self.port.write(self.waits.popleft())
        return sum(map(len, self.waits))

    def read(self, n: int) -> bytes:
        return self.port.read(n)

    def write(self, frame: bytes) -> None:
        self.waits.append(frame)

    def reset_output_buffer(self) -> None:
        pass


def run(*args) -> None:
    usual = radio._open  # noqa: SLF001
    radio._open = lambda *told: Port(usual(*told))  # noqa: SLF001
    radio._run(*args)  # noqa: SLF001
