"""What every test gets, and what tests of several kinds can ask for."""

import contextlib
import os
import struct
import threading
import time
from collections.abc import Callable, Iterator

import pytest
import torch

from air65.hardware import betaflight, crsf

# One or a few drones at a time: more threads only get in each other's way.
torch.set_num_threads(1)


class Module:
    """A radio module and a drone at the far end of a serial line."""

    def __init__(self, answers: bool = True, arms: bool = True, name: str | None = None):
        import pty
        import tty

        self.far, near = pty.openpty()
        tty.setraw(near)
        self.port, self.near = os.ttyname(near), near
        self.drone = betaflight.Receiver()
        self.answers, self.arms, self.name = answers, arms, name
        self.frames: list[tuple[float, bool, betaflight.Sticks]] = []
        self.open, self.deaf = True, False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self) -> None:
        reader, last = crsf.Reader(), 0.0
        os.set_blocking(self.far, False)
        while self.open:
            data = b""
            with contextlib.suppress(BlockingIOError, OSError):
                data = b"" if self.deaf else os.read(self.far, 4096)
            for kind, payload in reader.feed(data):
                assert kind == crsf.CHANNELS
                self.drone.take(crsf.channels_in(payload))
                self.frames.append((time.monotonic(), self.drone.armed, self.drone.sticks))
            if self.answers and time.monotonic() - last > 0.05:
                last = time.monotonic()
                mode = self.name or self.drone.mode
                if not self.arms:
                    mode = mode.rstrip("*") + "*"
                told = crsf.frame(crsf.FLIGHT_MODE, mode.encode() + b"\0")
                told += crsf.frame(crsf.BATTERY, struct.pack(">HH", 42, 0) + bytes(4))
                with contextlib.suppress(OSError):
                    os.write(self.far, told)
            time.sleep(0.001)

    def unplug(self) -> None:
        self.open = False
        self.thread.join()
        with contextlib.suppress(OSError):
            os.close(self.near)
            os.close(self.far)

    def off_after(self, moment: float, patience: float = 3.0) -> float:
        """How long after `moment` the motors went off."""
        end = time.monotonic() + patience
        while time.monotonic() < end:
            for at, armed, _ in list(self.frames):
                if at > moment and not armed:
                    return at - moment
            time.sleep(0.005)
        raise AssertionError("the motors are still on")


@pytest.fixture
def module() -> Iterator[Callable[..., Module]]:
    """Makes radio modules with a drone behind each, and unplugs them afterwards."""
    pytest.importorskip("pty", reason="needs a pseudo-terminal, which Windows doesn't have")
    pytest.importorskip("serial")
    made = []

    def make(**kind) -> Module:
        made.append(Module(**kind))
        return made[-1]

    yield make
    for one in made:
        one.unplug()
