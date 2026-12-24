"""Turns a flight log into what the page of the best run plays: a real flight, one of the stand-in
or a simulated one, round a track of pipes.

A real drone's true place is known to nobody, so what is shown is where it believed it was, and how
sure it was of that. What its detector found in a picture can't be checked either: its joints are
all shown as found, with how many of them fit the track.
"""

import math
import subprocess
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch

from air65.hardware.receiver import exactly, piped
from air65.records.debrief import GOING_ON, describe
from air65.records.flightlog import FILM_ENDING, Flight, read
from air65.records.footage import RAW, ffmpeg_with
from air65.records.pair import Side
from air65.tracks.circuit import load
from air65.tracks.circuit_race import LAPS_TIMED
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import SURE

from .best_film import encoder
from .best_run import FOUND, air_between, track_of

DT = 0.01  # s, from one row of the page's to the next
FILM_HZ = 60
LINES = WIDTH // 2  # of the picture that the large view shows


def _rounded(rows: np.ndarray) -> list[Any]:
    return [[round(x, 4) for x in row] for row in rows.tolist()]


def _late_s(side: Side) -> float:
    """How far back what it believed in a frame was so: a pilot waits for the pictures of a
    moment before it makes up its mind about where it was then."""
    return side.flight.start["filter"]["wait"] * side.flight.start["stick_dt"]


def _laps(side: Side) -> tuple[list[float], list[float]]:
    """When each lap began, and how long they took. A lap runs from gate 1 to gate 1."""
    late = _late_s(side)
    crossings = [max(0.0, t - late) for t, gate in side.passes.values() if gate == 0]
    return crossings, [b - a for a, b in pairwise(crossings)]


def _best(laps: list[float]) -> tuple[float | None, list[int] | None]:
    """The quickest laps in a row, and the first and the last of them, from 1."""
    runs = [sum(laps[i : i + LAPS_TIMED]) for i in range(len(laps) - LAPS_TIMED + 1)]
    if not runs:
        return None, None
    first = runs.index(min(runs))
    return round(min(runs), 3), [first + 1, first + LAPS_TIMED]


def _pictures(side: Side) -> list[dict[str, Any]]:
    out = []
    for picture in side.pictures:
        taken = picture.get("taken", picture.get("truth", {}).get("taken"))
        at = picture["t"] if taken is None else taken
        marks = [[round(c[0], 1), round(c[1], 1), FOUND] for c in picture["corners"] if c[4] > SURE]
        frames = (round(t / DT) for t in (at, picture["t"]))
        out.append(dict(zip(("at", "came"), frames, strict=True)))
        out[-1] |= {"marks": marks, "fitted": picture["fitted"]}
    return out


def summary(path: Path) -> dict[str, Any]:
    """What a list says of a log. ValueError if the page can't play it."""
    return _summary(Side(_round_pipes(path)))


def _round_pipes(path: Path) -> Flight:
    flight = read(path)
    if not flight.start.get("circuit"):
        raise ValueError(f"{path} is not of a flight round pipes")
    return flight


def _ending(side: Side) -> str:
    last = side.events[-1][1] if side.events else None
    return describe(last) if last and last["what"] not in GOING_ON else "no word of how"


def _summary(side: Side) -> dict[str, Any]:
    start = side.flight.start
    _, laps = _laps(side)
    policy = start.get("policy") or "none"
    plan = start.get("plan")
    return {
        "source": side.name,
        "pilot": policy if policy != "none" else f"none, a {plan}" if plan else "none",
        "track": track_of(load([start["circuit"]]), start["circuit"])["title"],
        "seconds": round(side.end, 1),
        "laps": len(laps),
        "best_s": _best(laps)[0],
        "ended": _ending(side),
        "written": side.written.timestamp(),
    }


def film_of(path: Path) -> Path | None:
    """The video that was kept of a flight, if there is one."""
    film = path.with_suffix(FILM_ENDING)
    return film if film.is_file() else None


def told(path: Path) -> dict[str, Any]:
    """All that the page is told of a logged flight, but its film."""
    side = Side(_round_pipes(path))
    start, about = side.flight.start, _summary(side)
    circuits = load([start["circuit"]])
    if joints := start["filter"].get("joints"):  # where they were found to stand
        circuits = circuits.standing(torch.tensor([joints], dtype=torch.float32))
    times = np.arange(int(side.end / DT) + 1) * DT
    late = _late_s(side)
    moments = [side.at(t + late) for t in times]
    place = np.array([p for p, _ in moments])
    frames = [side.frames[side.frame(t)] for t in times]
    beliefs = [side.frames[side.frame(t + late)] for t in times]
    pictures, arrived = _pictures(side), [p["t"] for p in side.pictures]
    newest = [bisect_right(arrived, t + 1e-9) - 1 for t in times]
    crossings, laps = _laps(side)
    best_s, best_laps = _best(laps)
    rows: dict[str, list[Any]] = {
        "position": _rounded(place),
        "attitude": _rounded(np.array([q for _, q in moments])),
        "velocity": _rounded(np.array([f["velocity"] for f in beliefs])),
        "sticks": _rounded(np.array([f["sticks"] for f in frames])),
        "charge": [round(f["charge"], 4) for f in frames],
        "volts": [f["volts"] for f in frames],
        "gate": [f["next_gate"] for f in beliefs],
        "doubt": [f["doubt"] for f in beliefs],
        "phase": [f["phase"] for f in frames],
        "air": [
            round(x, 4)
            for x in air_between(
                torch.tensor(place, dtype=torch.float32), circuits.pipes, circuits.joints
            ).tolist()
        ],
        "picture": newest,
        "video_frames": [pictures[i]["came"] - pictures[i]["at"] if i >= 0 else 0 for i in newest],
    }
    if all("truth" in frame for frame in frames):  # only a simulator knows it
        rows["believed"] = rows["position"]
        rows["was"] = _rounded(np.array([f["truth"]["position"] for f in beliefs]))
    return about | {
        "kind": "log",
        "circuit": start["circuit"],
        "track": track_of(circuits, start["circuit"]),
        "best_s": best_s,
        "best_laps": best_laps,
        "laps": [round(lap, 3) for lap in laps],
        "crossings": [round(t, 3) for t in crossings],
        "crashed": side.ends_badly,
        "dt": DT,
        "lens": vars(Lens()),
        "rows": rows,
        "pictures": pictures,
        "film": None,
    }


def shape() -> dict[str, int]:
    """How the film of a logged flight is laid out, for the page."""
    return {"hz": FILM_HZ, "wide": WIDTH, "high": LINES, "lines": LINES}


def make_film(path: Path, out: Path) -> None:
    """Writes the video of a logged flight as the page plays it: evenly, on the clock of the log,
    with the picture that was taken at a moment over the one that had arrived by then."""
    flight = _round_pipes(path)
    video, side = film_of(path), Side(flight)
    if video is None:
        raise FileNotFoundError(f"no video was kept of {path.name}")
    films = flight.films
    late = median(
        [p["t"] - p["taken"] for p in flight.pictures if p.get("taken") is not None] or [0.0]
    )
    taken = [film["taken"] for film in films]
    came = [t + late for t in taken]
    out.parent.mkdir(parents=True, exist_ok=True)
    unfinished = out.with_name(f"unfinished-{out.name}")
    size = HEIGHT * WIDTH * 3
    black = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    read_from = ffmpeg_with("-i", str(video), *RAW, "-fps_mode", "passthrough", "pipe:1")
    top = (HEIGHT - LINES) // 2
    with (
        subprocess.Popen(read_from, stdout=subprocess.PIPE) as decoder,
        encoder(unfinished, WIDTH, LINES + HEIGHT, FILM_HZ, 16) as writer,
    ):
        frames, sink = piped(decoder.stdout), piped(writer.stdin)
        kept: dict[int, np.ndarray] = {-1: black}
        read_so_far = -1
        for i in range(math.ceil(side.end * FILM_HZ)):
            t = i / FILM_HZ + 1e-9
            shown, seen = bisect_right(taken, t) - 1, bisect_right(came, t) - 1
            while read_so_far < shown and (raw := exactly(frames, size)):
                read_so_far += 1
                kept[read_so_far] = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
            for old in [k for k in kept if 0 <= k < seen]:
                del kept[old]
            sharp, late_one = (kept.get(min(k, read_so_far), black) for k in (shown, seen))
            sink.write(sharp[top : top + LINES].tobytes() + late_one.tobytes())
        sink.close()
        frames.close()
        decoder.wait()
        if writer.wait():
            raise OSError("ffmpeg could not make the film")
    unfinished.replace(out)
