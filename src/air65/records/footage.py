"""Keeps the video of a flight, in a file next to its log.

    air65 footage --setup my-drone.toml --log logs      records a flight by hand

The pictures are those that the detector looks at, 320 by 240, nearly as sharp as they came. The log
says when each of them was taken, because pictures over the air don't come evenly. ffmpeg does the
encoding, in a process of its own that can't hold up the drone: if it falls behind, pictures are
left out, and the log says how many.
"""

import argparse
import contextlib
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from air65.hardware.radio import enter_pressed
from air65.hardware.receiver import PICTURE_BYTES, Picture, Receiver, exactly, piped
from air65.hardware.setup import Setup
from air65.leaving import leave_when_killed
from air65.vision.camera import HEIGHT, WIDTH

from .flightlog import FILM_ENDING, Flight, FlightLog

KEPT = 60  # pictures that may wait for ffmpeg: a second of them
FINISH_S = 10.0  # the most that the last ones may take
RAW = ("-f", "rawvideo", "-pix_fmt", "rgb24")


def ffmpeg_with(*arguments: str) -> list[str]:
    if not (ffmpeg := shutil.which("ffmpeg")):
        raise FileNotFoundError("ffmpeg isn't installed, and video needs it")
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", *arguments]


class Footage:
    """Writes the video of one flight. `note` is told the number of each picture that is in the
    file, from 0, and when it was taken."""

    def __init__(
        self, path: Path, note: Callable[[int, float], None], pictures_hz: float = 60.0
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)  # never over an older flight
        self.path, self._note = path, note
        self.count = self.left_out = 0
        self._waiting: queue.Queue[Picture | None] = queue.Queue(KEPT)
        self._ffmpeg = subprocess.Popen(
            ffmpeg_with(
                *("-y", *RAW, "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(pictures_hz)),
                *("-i", "pipe:0", "-fps_mode", "passthrough", "-threads", "2"),
                *("-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv444p"),
                str(path),
            ),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._pixels = piped(self._ffmpeg.stdin)
        self._thread = threading.Thread(target=self._write, name="footage", daemon=True)
        self._thread.start()

    def add(self, picture: Picture, taken: float) -> None:
        """Only puts it in a queue. `taken` is on the log's clock."""
        try:
            self._waiting.put_nowait(Picture(taken, picture.seen))
        except queue.Full:
            self.left_out += 1

    def _write(self) -> None:
        broken = False
        while picture := self._waiting.get():
            if broken:
                self.left_out += 1
                continue
            try:
                self._pixels.write(picture.seen.tobytes())
            except OSError:  # ffmpeg has given up, and close() says why
                broken = True
                self.left_out += 1
                continue
            self._note(self.count, picture.taken)
            self.count += 1

    def close(self) -> str | None:
        """Waits for the last pictures, and says what went wrong, if anything did."""
        end = time.monotonic() + FINISH_S
        with contextlib.suppress(queue.Full):
            self._waiting.put(None, timeout=FINISH_S)
            self._thread.join(FINISH_S)
        try:
            if self._thread.is_alive():
                raise subprocess.TimeoutExpired("ffmpeg", FINISH_S)
            _, errors = self._ffmpeg.communicate(timeout=max(1.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            self._ffmpeg.kill()
            self._ffmpeg.wait()
            return "the video isn't whole: ffmpeg took too long"
        if self._ffmpeg.returncode:
            return f"the video isn't whole: {errors.decode(errors='replace').strip()}"
        return f"{self.left_out} pictures aren't in the video" if self.left_out else None


def pictures(flight: Flight) -> Iterator[Picture]:
    """Those of a flight that has been read back, with the times they were taken."""
    path = flight.path.with_name(flight.start["film"])
    command = ffmpeg_with("-i", str(path), "-fps_mode", "passthrough", *RAW, "pipe:1")
    with subprocess.Popen(command, stdout=subprocess.PIPE) as ffmpeg:
        film = piped(ffmpeg.stdout)
        for noted in flight.films:
            if (pixels := exactly(film, PICTURE_BYTES)) is None:
                break  # cut off before the log was
            seen = np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3)
            yield Picture(noted["taken"], seen)
        film.close()


def by_hand(receiver: Receiver, folder: Path, asked_to_stop: Callable[[], bool]) -> Path:
    """Records until someone asks to stop or the video ends. Returns the log."""
    with FlightLog.new(folder, "by-hand", filmed=True, source="by hand") as log:
        film = Footage(log.path.with_suffix(FILM_ENDING), log.filmed, receiver.source.pictures_hz)
        began = time.monotonic()
        try:
            while not (asked_to_stop() or receiver.over):
                for picture in receiver.new():
                    if picture.taken >= began:
                        film.add(picture, picture.taken - began)
                time.sleep(0.002)
        finally:
            trouble = film.close()
            if trouble:
                log.event(time.monotonic() - began, trouble)
    print(f"{film.count} pictures in {film.path}. {trouble or ''}")
    return log.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", type=Path, required=True, help="see real.example.toml")
    parser.add_argument("--log", type=Path, required=True, metavar="FOLDER")
    args = parser.parse_args()
    leave_when_killed()
    with Receiver(Setup.read(args.setup).source) as receiver:
        print("Recording. Enter ends it.")
        by_hand(receiver, args.log, enter_pressed())
        if receiver.trouble:
            print(receiver.trouble)


if __name__ == "__main__":
    main()
