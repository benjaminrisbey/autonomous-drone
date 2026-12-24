"""The video that is kept with a flight log."""

import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from air65.hardware.receiver import Picture, Receiver, Source
from air65.records import footage
from air65.records.flightlog import FILM_ENDING, FlightLog, read
from air65.records.footage import Footage, by_hand, pictures
from air65.vision.camera import HEIGHT, WIDTH

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def scenes(n: int) -> list[Picture]:
    """Each has a bright bar in another place, noise like that of analog video, and a time that
    isn't quite even."""
    random = np.random.default_rng(0)
    made = []
    for i in range(n):
        seen = random.integers(60, 100, (HEIGHT, WIDTH, 3), np.uint8)
        seen[:, 3 * i : 3 * i + 20, 0] = 230
        made.append(Picture(i / 60 + 0.004 * random.random(), seen))
    return made


def recorded(folder, shown: list[Picture], filmed: bool = True) -> tuple[FlightLog, str | None]:
    with FlightLog.new(folder, "test", filmed=filmed) as log:
        video = Footage(log.path.with_suffix(FILM_ENDING), log.filmed)
        for picture in shown:
            video.add(picture, picture.taken)
            time.sleep(0.002)
        trouble = video.close()
    return log, trouble


def test_what_goes_in_comes_out(tmp_path):
    shown = scenes(80)
    log, trouble = recorded(tmp_path, shown)
    assert trouble is None
    kept = list(pictures(read(log.path)))
    assert len(kept) == len(shown)
    for was, now in zip(shown, kept, strict=True):
        assert now.taken == pytest.approx(was.taken, abs=1e-4)
        off = was.seen.astype(int) - now.seen
        assert np.abs(off).mean() < 4  # of 255. Noise is the hardest to keep.


def test_a_slow_ffmpeg_costs_pictures_and_no_time(tmp_path, monkeypatch):
    held = threading.Event()
    monkeypatch.setattr(footage, "KEPT", 5)
    with FlightLog.new(tmp_path, "test", filmed=True) as log:

        def note(number, taken):
            held.wait(10)
            log.filmed(number, taken)

        video = Footage(log.path.with_suffix(FILM_ENDING), note)
        began = time.monotonic()
        for picture in scenes(30):
            video.add(picture, picture.taken)
        assert time.monotonic() - began < 0.5
        held.set()
        assert "pictures aren't in the video" in (video.close() or "")
    kept = list(pictures(read(log.path)))
    assert len(kept) == 30 - video.left_out < 10


def test_an_ffmpeg_that_dies_is_reported_and_nothing_breaks(tmp_path):
    shown = scenes(40)
    with FlightLog.new(tmp_path, "test", filmed=True) as log:
        video = Footage(log.path.with_suffix(FILM_ENDING), log.filmed)
        for i, picture in enumerate(shown):
            video.add(picture, picture.taken)
            time.sleep(0.005)
            if i == 20:
                video._ffmpeg.kill()  # noqa: SLF001
        assert "isn't whole" in (video.close() or "")
    assert video.left_out > 0


def test_it_never_writes_over_a_video(tmp_path):
    path = tmp_path / f"a{FILM_ENDING}"
    path.write_text("a flight")
    with pytest.raises(FileExistsError):
        Footage(path, lambda *_: None)
    assert path.read_text() == "a flight"


def test_a_video_that_was_cut_off_can_be_read(tmp_path):
    log, _ = recorded(tmp_path, scenes(80))
    video = log.path.with_suffix(FILM_ENDING)
    video.write_bytes(video.read_bytes()[: video.stat().st_size // 2])
    kept = list(pictures(read(log.path)))
    assert 10 < len(kept) < 80


def test_logs_that_start_together_have_names_of_their_own(tmp_path):
    logs, gate = [], threading.Barrier(8)

    def start():
        gate.wait()
        logs.append(FlightLog.new(tmp_path, "test", filmed=True))

    threads = [threading.Thread(target=start) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for log in logs:
        log.close()
    assert len({log.path for log in logs}) == 8
    for log in logs:
        assert read(log.path).start["film"] == log.path.with_suffix(FILM_ENDING).name


def test_a_flight_by_hand_is_recorded(tmp_path):
    path = tmp_path / "video.nut"
    raw = [*footage.RAW, "-s", f"{WIDTH}x{HEIGHT}", "-r", "30", "-i", "-", "-c:v", "rawvideo"]
    whole = b"".join(p.seen.tobytes() for p in scenes(30))
    subprocess.run(["ffmpeg", "-loglevel", "error", *raw, str(path)], input=whole, check=True)
    with Receiver(Source(str(path), frames_hz=30, fields="", live=False)) as receiver:
        log = by_hand(receiver, tmp_path / "logs", lambda: False)
    flight = read(log)
    assert flight.start["source"] == "by hand"
    kept = list(pictures(flight))
    assert len(kept) >= 25
    assert kept[-1].taken - kept[0].taken == pytest.approx((len(kept) - 1) / 30, abs=0.1)
