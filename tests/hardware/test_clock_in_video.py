"""The whole video link behind the adapter, with a made-up radio signal."""

import os
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

from air65.hardware.clock_in_video import BIT_HEIGHT, BIT_WIDTH, BITS, LEFT, TOP, clock_in, measured
from air65.hardware.receiver import Receiver, Source
from air65.vision.camera import HEIGHT, WIDTH
from shared import ROOT

BUILT = ROOT / "video-sender" / "target" / "release" / "video-sender"
SENDER = Path(os.environ.get("VIDEO_SENDER", BUILT))


def shown(time_of_day: int) -> np.ndarray:
    seen = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    bits = time_of_day << 1 | time_of_day.bit_count() & 1
    top, bottom = round(TOP * HEIGHT), round((TOP + BIT_HEIGHT) * HEIGHT)
    for i in range(BITS):
        left = round((LEFT + i * BIT_WIDTH) * WIDTH)
        level = 255 * (bits >> (BITS - 1 - i) & 1)
        seen[top:bottom, left : left + round(BIT_WIDTH * WIDTH)] = level
    return seen


@pytest.mark.parametrize("time_of_day", [0, 1, 40_000, 65_535])
def test_the_clock_can_be_read(time_of_day):
    assert clock_in(shown(time_of_day)) == time_of_day


def test_a_damaged_clock_is_no_clock():
    seen = shown(40_000)
    seen[:, round((LEFT + 0.5 * BIT_WIDTH) * WIDTH) - 8 :][:, :16] = 0
    assert clock_in(seen) is None
    assert clock_in(np.full((HEIGHT, WIDTH, 3), 90, np.uint8)) is None


@pytest.mark.skipif(not SENDER.exists(), reason="video-sender isn't built")
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg does the receiving")
def test_video_comes_through_quickly():
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
    options = ("-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "320x240")
    source = Source(
        f"tcp://127.0.0.1:{port}?listen=1", (*options, "-framerate", "60"), 60.0, "", late_s=0.0
    )
    sender = subprocess.Popen([SENDER, "--test", "--to", f"127.0.0.1:{port}"])
    try:
        for _ in range(2):  # the second time, the sender has been there all along
            with Receiver(source) as receiver:
                link = measured(receiver, 3.0)
            print(link)
            assert len(link.late_s) > 0.9 * 3.0 * 59.94
            assert link.unread == 0
            # Half a picture still has to come after its middle line: 8 ms. The quickest tell what
            # the link itself takes, as this computer may be busy with other tests.
            assert 0.007 < np.quantile(link.late_s, 0.05) < 0.015
    finally:
        sender.kill()
        sender.wait()
