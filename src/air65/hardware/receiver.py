"""Video from the drone: from a USB receiver or capture stick, or from a recording that stands in.

ffmpeg does the reading, as it knows every kind of capture device on Linux and Windows, and hands
over plain pixels. Anything else that can put pictures on a pipe or in a file ffmpeg can open will
do as well, such as a program that receives analog video with a software radio.

Analog video sends the odd and the even lines of a picture one after the other, 60 (NTSC) or 50
(PAL) such fields a second, each its own moment. Capture sticks weave two of them into one frame.
The gate finder learned on single fields, so frames are taken apart again.
"""

import contextlib
import io
import math
import queue
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import IO, Self

import numpy as np

from air65.vision.camera import HEIGHT, WIDTH
from air65.vision.detector import Found

PICTURE_BYTES = WIDTH * HEIGHT * 3
ADDRESS = re.compile(r" @ 0x[0-9a-f]+")  # in what ffmpeg says, and new at each start
KEPT = 8  # pictures waiting for the pilot; more only means that it isn't looking
IN_STEP = (0.75, 1.25)  # beats from one frame to the next, when nothing holds them up
HOLD_UP_S = 1.0  # what is out of step for longer isn't held up: it comes like that

type Pipe = io.RawIOBase | io.BufferedIOBase  # one end of a pipe to another program


@dataclass(frozen=True)
class Picture:
    taken: float  # when its middle line was, s, on the clock of whoever delivers it
    seen: np.ndarray  # (HEIGHT, WIDTH, 3) of red, green, blue
    here: float = math.nan  # when it came, on the same clock, if it came from anywhere


@dataclass(frozen=True)
class Sighting:
    """A picture that was never drawn: a stand-in for the camera says what is in it."""

    taken: float  # as a Picture's
    found: Found


@dataclass(frozen=True)
class Source:
    """Where the video comes from.

    `options` say how ffmpeg should open it, such as ("-f", "v4l2", "-video_size", "720x480") on
    Linux or ("-f", "dshow", "-rtbufsize", "2M") on Windows.
    """

    input: str  # /dev/video0, video=USB Video, udp://..., or a file
    options: Sequence[str] = ()
    frames_hz: float = 29.97
    # Which lines of a frame are the older field: "tff" for the top one, "bff" for the one below, or
    # "" if the device delivers whole pictures.
    fields: str = "bff"
    crop: str = ""  # cuts off black edges, as ffmpeg's crop filter wants it: width:height:x:y
    late_s: float = 0.03  # from the camera until a picture is here; has to be measured
    live: bool = True  # a recording is played at its own speed, too, but may end

    def __post_init__(self) -> None:
        if self.fields not in ("", "tff", "bff"):
            raise ValueError("fields can be tff, bff or empty")

    @property
    def pictures_hz(self) -> float:
        return self.frames_hz * (2 if self.fields else 1)

    @property
    def oldest_s(self) -> float:
        """How old a picture can be when it is here. Two fields come at once, one older."""
        return self.late_s + (1 / self.pictures_hz if self.fields else 0.0)

    def command(self, ffmpeg: str = "ffmpeg") -> list[str]:
        crop, scale = (
            f"crop={self.crop}," if self.crop else "",
            f"scale={WIDTH}:{HEIGHT}:flags=area",
        )
        filters = f"{crop}{scale},format=rgb24"
        if self.fields:
            # The older field above the newer one, in one picture. The filter separatefields would
            # give two, but ffmpeg lets the second go only when the next frame comes in.
            older, newer = ("top", "bottom") if self.fields == "tff" else ("bottom", "top")
            filters = (
                f"{crop}split[a][b];[a]field={older},{scale}[older];[b]field={newer},{scale}[newer];"
                "[older][newer]vstack,format=rgb24"
            )
        hurry = ["-flags", "low_delay", "-threads", "1"]
        if self.live:  # nobuffer throws away what comes in while ffmpeg works out what it is
            hurry += ["-fflags", "nobuffer", "-probesize", "32", "-analyzeduration", "0"]
        else:
            hurry += ["-re"]
        return [
            *(ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"),
            *hurry,
            *self.options,
            *("-i", self.input, "-an", "-vf", filters),
            # With more threads, each picture would wait until the next one has come.
            *("-fps_mode", "passthrough", "-threads", "1"),
            *("-f", "rawvideo", "-flush_packets", "1", "pipe:1"),
        ]


@dataclass
class Beat:
    """Tells from when frames came when they were filmed, which was one beat apart. After a hold-up
    several come at once, and each of them is older than it looks."""

    beat_s: float
    late_s: float  # from the camera until a frame is here
    filmed: float = -math.inf
    came: float = -math.inf
    gap: float = math.inf  # beats between the last two that came
    in_step_at: float = -math.inf  # when one last came as it should

    def filmed_at(self, here: float) -> float:
        """Call it for every frame, with the moment it came."""
        gap, before = (here - self.came) / self.beat_s, self.gap
        early, late = IN_STEP
        sparse = min(gap, before) > late  # its source has fewer than it says
        newest = here - self.late_s
        if early < gap < late or sparse or here - self.in_step_at > HOLD_UP_S:
            self.filmed, self.in_step_at = newest, here
        else:  # it has waited behind the one before it, and was filmed a beat later
            self.filmed = min(newest, self.filmed + self.beat_s)
        self.came, self.gap = here, gap
        return self.filmed


class Receiver:
    """Use it in a `with`. new() gives the pictures that have come in since the last call."""

    def __init__(self, source: Source, clock: Callable[[], float] = time.monotonic) -> None:
        if not (ffmpeg := shutil.which("ffmpeg")):
            raise FileNotFoundError("ffmpeg isn't installed, and video needs it")
        self.source, self._clock = source, clock
        self._waiting: queue.Queue[Picture] = queue.Queue(KEPT)
        self._errors: list[str] = []
        self.count = self.missed = 0
        self._ffmpeg = subprocess.Popen(
            source.command(ffmpeg), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        self._pixels, self._complaints = piped(self._ffmpeg.stdout), piped(self._ffmpeg.stderr)
        self._threads = [
            threading.Thread(target=work, name=name, daemon=True)
            for work, name in ((self._receive, "video"), (self._listen, "video errors"))
        ]
        for thread in self._threads:
            thread.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _receive(self) -> None:
        last, beat = -math.inf, Beat(1 / self.source.frames_hz, self.source.late_s)
        in_frame = 2 if self.source.fields else 1
        while (pixels := exactly(self._pixels, in_frame * PICTURE_BYTES)) is not None:
            here = self._clock()
            newest = beat.filmed_at(here)
            seen = np.frombuffer(pixels, np.uint8).reshape(in_frame, HEIGHT, WIDTH, 3)
            for i in range(in_frame):  # they come at once, but weren't filmed at once
                taken = newest - (in_frame - 1 - i) / self.source.pictures_hz
                last = max(taken, last)
                self.count += 1
                self._keep(Picture(last, seen[i], here))

    def _keep(self, picture: Picture) -> None:
        while True:
            try:
                self._waiting.put_nowait(picture)
                return
            except queue.Full:  # the newest matter most
                with contextlib.suppress(queue.Empty):
                    self._waiting.get_nowait()
                    self.missed += 1

    def _listen(self) -> None:
        for line in self._complaints:
            self._errors = [
                *self._errors[-4:],
                ADDRESS.sub("", line.decode(errors="replace").strip()),
            ]

    @property
    def over(self) -> bool:
        """Whether no more will come."""
        return not self._threads[0].is_alive() and self._waiting.empty()

    @property
    def trouble(self) -> str:
        """What ffmpeg last complained about."""
        return "; ".join(self._errors)

    def new(self) -> list[Picture]:
        pictures = []
        with contextlib.suppress(queue.Empty):
            while True:
                pictures.append(self._waiting.get_nowait())
        return pictures

    def close(self) -> None:
        self._ffmpeg.terminate()
        try:
            self._ffmpeg.wait(2.0)
        except subprocess.TimeoutExpired:
            self._ffmpeg.kill()
            self._ffmpeg.wait()
        for thread in self._threads:
            thread.join(1.0)
        self._pixels.close()
        self._complaints.close()


def piped(stream: IO[bytes] | None) -> Pipe:
    """A program's pipe, which it only has if it was started with one."""
    if not isinstance(stream, io.RawIOBase | io.BufferedIOBase):
        raise ValueError("the program was started without this pipe")
    return stream


def exactly(pipe: Pipe, count: int) -> bytearray | None:
    """So many bytes, or None if the pipe ends before that."""
    data = bytearray(count)
    view, got = memoryview(data), 0
    while got < count:
        size = pipe.readinto(view[got:])
        if not size:
            return None
        got += size
    return data
