"""Marks the pipes' joints in a real video, to teach the detector with it:

    air65 marking logs/2026-..._by-hand.jsonl --setup my-drone.toml --circuit track1

`air65 footage` records such a video while someone flies by hand, beginning on the floor.
Slowly is best. It works out where the camera was all along (tracing.py), and so where every joint
is in each picture, also where the detector missed it. It writes the marked pictures to a file, and
a page to look through them. Those that are wrong can then be left out:

    air65 marking --drop labels/2026-..._by-hand.pt 14 203

It also finds out what the lens is like, and prints that for the setup file.
"""

import argparse
import base64
import shlex
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from air65.hardware.setup import Setup
from air65.navigation.eyes import READOUT_S
from air65.paths import DETECTOR
from air65.records.flightlog import Flight, read
from air65.records.footage import RAW, ffmpeg_with, pictures
from air65.records.pages import filled
from air65.tracks.circuit import load
from air65.tracks.layouts import names
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import SURE, Detector, Found, corners_in, wanted

from .labels import Labels
from .tracing import Scenery, Trace, Tracer, calibrated, joined, slopes

EVERY_S = 0.1  # between the pictures that are kept: those in between look much the same
CERTAIN_PX = 1.0  # nothing is asked for that may be further than this from where we think it is
SAME_PX = 4.0  # an answer this near is the thing itself
NEARBY_S = 0.25  # what was found this shortly before and after a picture is in it, too
AT_ONCE = 32  # pictures
PAGE = Path(__file__).with_name("labels.html")
FOUND, MISSED, UNSURE = "found", "missed", "unsure"


def seen_in(flight: Flight, detector: Detector, device: str) -> tuple[Tensor, Found]:
    """When each picture was taken, and what the detector finds in it."""
    detector, times, lots, waiting = detector.to(device), [], [], []

    def look() -> None:
        with torch.no_grad():
            found = corners_in(detector(torch.stack(waiting).to(device).float() / 255))
        lots.append(Found(*(x.cpu() for x in (found.spot, found.middle, found.sure))))
        waiting.clear()

    for picture in pictures(flight):
        times.append(picture.taken)
        waiting.append(_upright(picture.seen))
        if len(waiting) == AT_ONCE:
            look()
    if waiting:
        look()
    if not times:
        raise ValueError(f"{flight.path.name} has no video")
    joint = (torch.cat([getattr(f, n) for f in lots]) for n in ("spot", "middle", "sure"))
    return torch.tensor(times).double(), Found(*joint)


def _upright(seen: np.ndarray) -> Tensor:
    return torch.from_numpy(seen.copy()).permute(2, 0, 1)


def known_nearby(times: Tensor, traces: list[Trace]) -> Tensor:
    """Which things the detector found a little before each picture of the traces, and also a little
    after it: so they were there, and nothing hid them, in between as well."""
    nearby = []
    for trace in traces:
        when = times[trace.pictures]
        apart = when[None] - when[:, None]
        before, after = (
            (((side * apart > 0) & (side * apart < NEARBY_S)).double() @ trace.fits.double()) > 0
            for side in (-1, 1)
        )
        nearby.append(before & after)
    return torch.cat(nearby)


@dataclass(frozen=True)
class Marked:
    labels: Labels
    state: list[list[str]]  # for each picture and each thing that may be in it: "" if it isn't
    strange: list[Tensor]  # the answers that belong to nothing


@torch.no_grad()
def marked(
    flight: Flight, times: Tensor, found: Found, tracer: Tracer, traces: list[Trace]
) -> Marked:
    """Some pictures from all along the flight, and what is where in them."""
    all_of = torch.cat([t.pictures for t in traces])
    poses, cov = joined([t.poses for t in traces]), torch.cat([t.cov for t in traces])
    last, rows = -EVERY_S, []
    for row, when in enumerate(times[all_of].tolist()):
        if when - last >= EVERY_S - 1e-3:
            rows.append(row)
            last = when
    numbers, poses, cov = all_of[rows], poses[rows], cov[rows]
    wanted_ones = set(numbers.tolist())
    shown = torch.stack(
        [_upright(p.seen) for i, p in enumerate(pictures(flight)) if i in wanted_ones]
    )

    corners = tracer.scenery.find(poses.view(tracer.readout_s), tracer.lens)
    doubt = []
    for some in torch.arange(len(rows)).split(AT_ONCE):
        _, h = slopes(poses[some], tracer.scenery.points, tracer.lens, tracer.readout_s)
        doubt.append((torch.einsum("bkpi,bij,bkpj->bk", h, cov[some], h) / 2).sqrt())
    certain = torch.cat(doubt) < CERTAIN_PX

    spots, seen = corners.spot.flatten(1, 2), corners.seen.flatten(1)
    sure = found.sure[numbers] > SURE
    gap = (found.spot[numbers][:, :, None] - spots[:, None]).norm(dim=-1)
    gap = gap.masked_fill(~sure[..., None], torch.inf)
    hit = gap.amin(1) < SAME_PX
    # What it didn't find may be hidden by something that isn't on the plan.
    asked = certain & (hit | known_nearby(times, traces)[rows])
    corners = replace(corners, fair=corners.fair & ~(seen & ~asked))  # the others are left open
    find, either = (x.flatten(1) for x in wanted(corners))
    state = [
        [
            (FOUND if hit[i, k] else MISSED) if find[i, k] else UNSURE if either[i, k] else ""
            for k in range(find.shape[1])
        ]
        for i in range(len(rows))
    ]
    near_any = gap.masked_fill(~seen[:, None], torch.inf).amin(-1) < SAME_PX
    strange = [found.spot[n][sure[i] & ~near_any[i]] for i, n in enumerate(numbers.tolist())]
    return Marked(Labels(shown, corners, numbers, len(times)), state, strange)


def jpegs(shown: Tensor) -> Iterator[bytes]:
    """The pictures (n, 3, HEIGHT, WIDTH), as a browser can show them."""
    command = ffmpeg_with(
        *(*RAW, "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "25", "-i", "pipe:0"),
        *("-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj444p", "-f", "image2pipe", "pipe:1"),
    )
    pixels = shown.permute(0, 2, 3, 1).contiguous().numpy().tobytes()
    done = subprocess.run(command, input=pixels, stdout=subprocess.PIPE, check=True).stdout
    # Within a JPEG's data these two bytes never follow each other.
    yield from (part + b"\xff\xd9" for part in done.split(b"\xff\xd9")[:-1])


def page(flight: Flight, times: Tensor, marks: Marked, file: Path) -> str:
    labels, c = marks.labels, marks.labels.corners
    spots = c.spot.flatten(1, 2).tolist()
    shown, drawn = [], jpegs(labels.pictures)
    for i, (number, jpeg) in enumerate(zip(labels.numbers.tolist(), drawn, strict=True)):
        things = [
            [round(x, 1), round(y, 1), round(c.size[i, k].item(), 1), s]
            for k, ((x, y), s) in enumerate(zip(spots[i], marks.state[i], strict=True))
            if s
        ]
        strange = [[round(v, 1) for v in spot] for spot in marks.strange[i].tolist()]
        picture = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        shown.append([number, round(times[number].item(), 2), picture, things, strange])
    command = f"uv run air65 marking --drop {shlex.quote(file.as_posix())}"
    told = {"name": flight.path.stem, "command": command, "size": [WIDTH, HEIGHT]}
    return filled(PAGE, LABELS=told | {"pictures": shown})


def lens_to_paste(lens: Lens) -> str:
    names_ = ("diagonal_deg", "bend", "middle_x", "middle_y", "tilt_deg")
    return "\n".join(["[lens]", *(f"{n} = {getattr(lens, n):.4g}" for n in names_)])


def mark(
    flight: Flight, setup: Setup, scenery: Scenery, detector: Detector, device: str
) -> tuple[Tensor, Tracer, list[Trace], Marked]:
    times, found = seen_in(flight, detector, device)
    tracer = Tracer(scenery, setup.lens, READOUT_S)
    stands = torch.tensor(setup.place) if setup.place else None
    traces = tracer.trace(times, found, stands)
    if traces:
        tracer = calibrated(tracer, found, traces)
        traces = tracer.trace(times, found, stands)
    if not traces:
        raise ValueError(
            "it is nowhere clear where the camera was. Does the plan fit what stands there, and "
            "does the detector find anything? `air65 remote --video-only` tells."
        )
    return times, tracer, traces, marked(flight, times, found, tracer, traces)


def drop(told: list[str]) -> None:
    path = Path(told[0])
    labels = Labels.load(path)
    left = labels.without([int(n) for n in told[1:]])
    left.save(path)
    print(f"{len(labels) - len(left)} pictures left out, {len(left)} left in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logs", type=Path, nargs="*", help="flights with video")
    parser.add_argument("--setup", type=Path, help="the drone's setup file")
    parser.add_argument("--circuit", choices=names(), default="track1", help="the pipes")
    parser.add_argument("--out", type=Path, default=Path("labels"), metavar="FOLDER")
    parser.add_argument(
        "--detector", type=Path, default=DETECTOR, help="to find the first ones with"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--drop", nargs="+", metavar=("FILE", "NUMBER"), help="leave these out")
    parser.add_argument("--again", action="store_true", help="mark also those marked before")
    args = parser.parse_args()
    if args.drop:
        try:
            drop(args.drop)
        except (OSError, ValueError) as error:
            sys.exit(str(error))
        return
    if not (args.logs and args.setup):
        parser.error("it needs a flight's log and --setup")
    try:
        setup = Setup.read(args.setup)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    how = setup, Scenery.of(load([args.circuit])), Detector.load(args.detector), args.device
    failed = False
    for log in args.logs:
        file = args.out / f"{log.stem}.pt"
        if file.exists() and not args.again:  # some of its pictures may have been left out since
            print(f"{log.name}: marked before, in {file}. --again marks it anew")
            continue
        try:
            print(f"{log.name}: {marked_into(file, read(log), *how)}")
        except (OSError, ValueError) as error:
            print(f"{log.name}: {error}", file=sys.stderr)
            failed = True
    sys.exit(int(failed))


def marked_into(
    file: Path, flight: Flight, setup: Setup, scenery: Scenery, detector: Detector, device: str
) -> str:
    """Marks a flight's pictures, saves them with a page to look through them, and says how that
    went."""
    times, tracer, traces, marks = mark(flight, setup, scenery, detector, device)
    marks.labels.save(file)
    html = file.with_suffix(".html")
    html.write_text(page(flight, times, marks, file), encoding="utf-8")
    known = sum(len(t.pictures) for t in traces)
    states = [s for row in marks.state for s in row]
    return (
        f"it is clear where the camera was in {known} of {len(times)} pictures. "
        f"{len(marks.labels)} of them are in {file}, with {states.count(FOUND)} things that the "
        f"detector found and {states.count(MISSED)} that it missed. Look through them: {html}\n"
        f"For the setup file, though the tilt is only what it was:\n{lens_to_paste(tracer.lens)}"
    )


if __name__ == "__main__":
    main()
