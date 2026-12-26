"""How late the video link is, from the clock in the test picture of video-sender:

    video-sender --test                             # wherever the video will be received
    air65 clock-in-video --setup my-drone.toml

That is the part of the delay behind the adapter: decoding, sending, and ffmpeg. The camera, the
transmitter and the adapter add theirs, and `air65 fit --delay` measures all of it in flight. If the
sender runs on Windows and this in WSL, their clocks can differ by some milliseconds.
"""

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import numpy as np

from air65.leaving import leave_when_killed
from air65.vision.camera import HEIGHT, WIDTH

from .receiver import Receiver
from .setup import Setup

BITS = 17  # as in video-sender/src/signal.rs: the time, highest bit first, and one to check it
LEFT, TOP, BIT_WIDTH, BIT_HEIGHT = 0.075, 0.08, 0.05, 0.1  # of the picture
AROUND = 65536  # after so many tenths of a millisecond it begins again
FIRST_S = 1.0  # the beginning of a link isn't counted


def clock_in(seen: np.ndarray) -> int | None:
    """The time of day when the middle line of this picture was sent, in tenths of a millisecond and
    without the higher digits. None if there is no clock in it."""
    rows = slice(round((TOP + 0.3 * BIT_HEIGHT) * HEIGHT), round((TOP + 0.7 * BIT_HEIGHT) * HEIGHT))
    middles = ((LEFT + (np.arange(BITS) + 0.5) * BIT_WIDTH) * WIDTH).astype(int)
    level = np.stack([seen[rows, x - 2 : x + 3].mean() for x in middles])
    if ((level > 60) & (level < 195)).any():
        return None
    bits = (level > 128).astype(int)
    if bits.sum() % 2:
        return None
    return int("".join(map(str, bits[:-1])), 2)


@dataclass(frozen=True)
class Link:
    late_s: np.ndarray  # of each picture, when it could be used
    unread: int  # pictures without a clock in them
    seconds: float

    @override
    def __str__(self) -> str:
        late = 1000 * self.late_s
        middle, most, worst = np.quantile(late, (0.5, 0.99, 1.0))
        return (
            f"{len(late) / self.seconds:.1f} pictures a second. They are here {middle:.1f} ms "
            f"after their middle line was sent, 99 in 100 within {most:.1f} ms, the last within "
            f"{worst:.1f} ms. {self.unread} had no clock that could be read."
        )


def measured(receiver: Receiver, seconds: float, patience_s: float = 20.0) -> Link:
    late, unread, began, gives_up = [], 0, None, time.monotonic() + patience_s
    while began is None or time.monotonic() < began + FIRST_S + seconds:
        to_day = time.time() - time.monotonic()
        for picture in receiver.new():
            began = began or time.monotonic()
            if time.monotonic() < began + FIRST_S:
                continue
            sent = clock_in(picture.seen)
            if sent is None:
                unread += 1
                continue
            apart = (10_000 * (picture.here + to_day) - sent) % AROUND
            late.append((apart - AROUND if apart > AROUND / 2 else apart) / 10_000)
        if receiver.over or (began is None and time.monotonic() > gives_up):
            raise ValueError(receiver.trouble or "no video comes in")
        time.sleep(0.001)
    if not late:
        raise ValueError("video comes in, but without the clock. Was it started with --test?")
    return Link(np.array(late), unread, seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", type=Path, required=True, help="see real.example.toml")
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    leave_when_killed()
    try:
        source = replace(Setup.read(args.setup).source, late_s=0.0)
        print(f"Waiting for the test picture on {source.input}")
        with Receiver(source) as receiver:
            print(measured(receiver, args.seconds))
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
