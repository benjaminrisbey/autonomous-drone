"""Finds the best run of a pilot, and keeps all there is to see of it for the dashboard's page:

    air65 best-run                                      the newest pilot, on Track 1
    air65 best-run --pilot runs/swift1 --name swift1    a folder with its pipes.pt and pipes.json
    air65 best-run --rooms runs/rooms/tested.pt --hall crossfit_gym
    air65 best-run --draw runs/best/swift1              only draws the pictures of a kept run again

First many drones fly ten laps each, with a stand-in for the detector. The quickest that made no
mistake then fly again, now with every picture of their cameras drawn and the real detector looking
at it. The best run is the one of those with ten clean laps and the quickest three in a row.

It is kept in a folder: run.json is what the page shows, run.mp4 what the camera saw, and the rest
is for drawing that again. best_film.py draws it.
"""

import argparse
import itertools
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, override

import numpy as np
import torch
from torch import Tensor

from air65.navigation.eyes import DRAWN_BADNESS, Draw
from air65.navigation.joint_sight import JointEyes, JointSight
from air65.pilots.policy import Wants, to_sticks
from air65.pilots.real import Conditions
from air65.tracks.circuit import (
    JOINT_RADIUS_M,
    PIPE_RADIUS_M,
    Circuits,
    load,
    nearest_on,
)
from air65.tracks.circuit_race import LAPS_TIMED, CircuitRace
from air65.tracks.layouts import about
from air65.tracks.layouts import names as circuit_names
from air65.vision.camera import HEIGHT, WIDTH, View
from air65.vision.detector import SURE, Found, corners_in
from air65.vision.pipework import find_joints
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.video import analog

from . import best_film
from .pipe_pilots import NEWEST, PipePilot
from .racers import Given, Racers

KEPT = Path("runs/best")
LAPS = 10
LONGEST_S = 60.0
AFTER_S = 1.0  # that a run is followed after its last lap
NEAR_PX = 5.0  # an answer this near to a joint, or on it, is that joint
FOUND, MISSED, MISTAKEN = range(3)  # what became of a joint in a picture
SEEN = "seen.npy"  # every picture that the detector was given, (k, HEIGHT, WIDTH, 3)


@dataclass(frozen=True)
class Hall:
    """A real room round the track, and how it stands there."""

    rooms: RealRooms  # of one room
    size: float
    turn: float  # rad

    @classmethod
    def of(cls, path: Path, name: str, size: float, turn: float) -> "Hall":
        rooms = RealRooms.load(path)
        if name not in rooms.names:
            raise ValueError(f"{path} has no room {name}, only {', '.join(rooms.names)}")
        i = rooms.names.index(name)
        parts = ("light", "near", "height_m", "free_m", "shade")
        one = (getattr(rooms, part)[i : i + 1].clone() for part in parts)
        return cls(RealRooms((name,), *one), size, turn)

    def round(self, circuits: Circuits, n: int, device: torch.device) -> RealScene:
        """For n drones, with the middle of the track where the photo was taken."""
        parts = {k: v.to(device) for k, v in vars(self.rooms).items() if k != "names"}
        ends = circuits.pipes[0].flatten(0, 1)
        ends = ends[ends[:, 2] < 1.0]  # the spare ones are far below the floor
        middle = (ends.amin(0) + ends.amax(0)) / 2
        up = -float(self.rooms.height_m[0]) * self.size
        spot = torch.tensor([float(middle[0]), float(middle[1]), up], device=device)
        return RealScene(
            RealRooms(self.rooms.names, **parts),
            torch.zeros(n, dtype=torch.long, device=device),
            spot.expand(n, 3),
            torch.full((n,), self.turn, device=device),
            torch.full((n,), self.size, device=device),
        )


class FinalEyes(JointEyes):
    """Draws every picture of some of the drones, and keeps those that the detector is given."""

    finalists: tuple[int, ...] = ()
    batch = 4  # pictures at once

    def follow(self, finalists: Iterable[int], batch: int) -> None:
        self.finalists, self.batch = tuple(finalists), batch
        self.settings.text[:] = self.settings.edge[:] = False  # their pictures have no words on
        self.going = torch.zeros(self.race.sim.n, dtype=torch.bool, device=self.race.sim.device)
        self.going[list(self.finalists)] = True
        self.pictures: dict[int, Tensor] = {}  # the last of each

    @override
    def picture(self, state: tuple[Tensor, Tensor, Tensor, Tensor], mask: Tensor) -> Found:
        view = View(*state, self.readout)
        found = self._guess(view)
        some = (mask & self.going & ~self.race.sim.crashed).nonzero()[:, 0]
        self.pictures = {}
        if len(some):
            most = found.sure.shape[1]
            spare = -len(some) % self.batch
            for part in torch.cat((some, some[:1].expand(spare))).split(self.batch):
                video, seen = self._look(view, part, most)
                found.spot[part], found.middle[part] = seen.spot, seen.middle
                found.sure[part] = seen.sure
                small = (video * 255).round().byte().permute(0, 2, 3, 1).cpu()
                self.pictures |= dict(zip(part.tolist(), small, strict=True))
        return found

    def _look(self, view: View, some: Tensor, most: int) -> tuple[Tensor, Found]:
        exposure = torch.full((len(some),), 0.004, device=some.device)
        light = self.renderer.draw(
            self.scene.pick(some),
            self.work.pick(some),
            view.pick(some),
            self.lens.pick(some),
            exposure,
            self.random,
        )
        video = analog(light, self.random, DRAWN_BADNESS, self.settings.pick(some))
        return video, corners_in(self.detector(video), most)


class FinalSight(JointSight):
    """A JointSight whose eyes can draw the pictures of some of its drones."""

    eyes: FinalEyes

    @override
    def _new_eyes(
        self, race: CircuitRace, seed: int, draw: Draw, conditions: Conditions
    ) -> FinalEyes:
        return FinalEyes(race, seed, Draw.ALL, conditions)


def by_pictures(race: CircuitRace, wants: Wants, conditions: Conditions, seed: int) -> FinalSight:
    """What racers of the final fly by."""
    return FinalSight(race, wants, conditions, seed)


@dataclass
class Book:
    """How the laps of n drones go."""

    race: CircuitRace
    finished: Tensor = field(init=False)  # s, nan before that
    failed: Tensor = field(init=False)
    best: Tensor = field(init=False)  # s, the quickest LAPS_TIMED laps in a row
    ended_at: Tensor = field(init=False)  # the lap that was the last of those
    crossings: list[list[float]] = field(init=False)  # of gate 1

    def __post_init__(self) -> None:
        like = self.race.time
        self.finished, self.failed = (torch.full_like(like, math.nan) for _ in range(2))
        self.best = torch.full_like(like, math.inf)
        self.ended_at = torch.zeros_like(self.race.laps)
        self.crossings = [[] for _ in range(len(like))]

    @property
    def going(self) -> Tensor:
        return self.finished.isnan() & self.failed.isnan()

    def note(self, now_s: float, before: Tensor, over: Tensor) -> None:
        """Call after each frame, with when gate 1 was last crossed before it, and who is out."""
        race, was_going = self.race, self.going
        going, latest = was_going & ~over, race.starts_of_laps[:, 0]
        for i in ((latest != before) & ~latest.isnan() & going).nonzero()[:, 0].tolist():
            self.crossings[i].append(float(latest[i]))
        quicker = going & (race.run_time < self.best)
        self.best = torch.where(quicker, race.run_time, self.best)
        self.ended_at = torch.where(quicker, race.laps, self.ended_at)
        self.finished = self.finished.masked_fill(going & (race.laps >= LAPS), now_s)
        self.failed = self.failed.masked_fill(was_going & over, now_s)

    def clean(self) -> list[int]:
        """Those that flew all the laps, the quickest first."""
        times = torch.where(self.finished.isnan(), math.inf, self.best)
        order = times.argsort().tolist()
        return [i for i in order if math.isfinite(times[i])]


def air_between(place: Tensor, pipes: Tensor, joints: Tensor, radius_m: float = 0.05) -> Tensor:
    """How much air there is between drones at these places (n, 3) and the nearest pipe or joint,
    of pipes (n or 1, p, 2, 3) and joints (n or 1, j, 3)."""
    here = place[:, None]
    near, _ = nearest_on(here, pipes[:, :, 0], pipes[:, :, 1])
    pipe = (near - here).norm(dim=-1).amin(-1) - PIPE_RADIUS_M
    joint = (joints - here).norm(dim=-1).amin(-1) - JOINT_RADIUS_M
    return torch.minimum(pipe, joint) - radius_m


def air_m(race: CircuitRace, who: Tensor) -> Tensor:
    """The same for these drones of a race."""
    pipes, joints = race.mine.pipes[who], race.mine.joints[who]
    return air_between(race.sim.position[who], pipes, joints, race.radius)


@torch.no_grad()
def heats(racers: Racers, say: bool = True) -> Book:
    """Everybody flies, with the stand-in for the detector."""
    race, book = racers.race, Book(racers.race)
    for frame in range(int(LONGEST_S / race.sim.stick_dt)):
        before = race.starts_of_laps[:, 0].clone()
        out = racers.step()
        book.note((frame + 1) * race.sim.stick_dt, before, out.done)
        if frame % 100 == 0:
            if say and frame % 500 == 0:
                print(
                    f"  {frame / 100:.0f} s flown, {int(book.going.sum())} still going", flush=True
                )
            if not book.going.any():
                break
    return book


@dataclass
class Tape:
    """What one drone did in each radio frame, and what it saw."""

    rows: list[list[float]] = field(default_factory=list)
    pictures: list[dict[str, Any]] = field(default_factory=list)


# What a row of a tape has, in this order: the page reads them by these names.
COLUMNS = {
    "position": 3,
    "attitude": 4,
    "velocity": 3,
    "rate": 3,
    "believed": 3,  # where the filter has it, at the time of the picture
    "was": 3,  # and where it was then
    "sticks": 4,
    "charge": 1,
    "volts": 1,
    "gate": 1,  # the next one
    "air": 1,
    "video_frames": 1,  # how late the picture is
    "stick_frames": 1,
    "picture": 1,  # the number of the last one that has arrived, -1 before any
}


def matched(found: Tensor, there: Tensor, size: Tensor) -> list[list[float]]:
    """The joints in one picture, and the answers that are none: [x, y, FOUND, MISSED or MISTAKEN].
    `found` (k, 2) are the detector's answers, `there` (j, 2) the joints it ought to find and
    `size` (j,) how large they look. Every answer and joint counts once, the nearest pair first."""
    marks: list[list[float]] = []
    apart = torch.cdist(there, found)
    apart = torch.where(apart <= (size / 2).clamp(min=NEAR_PX)[:, None], apart, math.inf)
    free_answers, free_joints = set(range(len(found))), set(range(len(there)))
    while free_answers and free_joints and math.isfinite(float(apart.min())):
        joint, answer = divmod(int(apart.argmin()), len(found))
        apart[joint], apart[:, answer] = math.inf, math.inf
        free_answers.discard(answer)
        free_joints.discard(joint)
        marks.append([*found[answer].tolist(), FOUND])
    marks += [[*there[i].tolist(), MISSED] for i in sorted(free_joints)]
    marks += [[*found[i].tolist(), MISTAKEN] for i in sorted(free_answers)]
    return [[round(x, 1), round(y, 1), kind] for x, y, kind in marks]


@torch.no_grad()
def final(
    racers: Racers, finalists: list[int], hall: Hall | None, folder: Path, batch: int
) -> tuple[Book, dict[int, Tape]]:
    """The finalists fly again by the pictures of their cameras. Leaves the pictures of each in
    the folder."""
    race, sim, book = racers.race, racers.race.sim, Book(racers.race)
    sight = racers.pilot.link
    if not isinstance(sight, FinalSight):
        raise TypeError("the final is flown by drawn pictures")
    eyes, started = sight.eyes, time.monotonic()
    if hall:
        eyes.scene = hall.round(race.mine, sim.n, sim.device)
    eyes.follow(finalists, batch)
    who = torch.tensor(finalists, device=sim.device)
    book.failed = torch.zeros_like(book.failed)  # nobody else counts
    book.failed[who] = math.nan
    tapes = {i: Tape() for i in finalists}
    # The pictures of a flight are too many to keep in memory for all of them.
    films = {i: (folder / f"film-{i}.raw").open("wb") for i in finalists}
    for frame in range(int(LONGEST_S / sim.stick_dt)):
        now = frame * sim.stick_dt
        state = sim.position, sim.attitude, sim.velocity, sim.rate
        numbers = [x[who].clone() for x in state]
        told = [x[who].clone().float()[:, None] for x in (sim.charge, sim.voltage, race.next_gate)]
        air = air_m(race, who)[:, None]
        sticks = racers.pilot.sticks()
        delay = sight.link.video_delay + 1
        _note_pictures(sight, finalists, tapes, films, delay)
        late = delay[who].float()[:, None], sight.link.stick_delay[who].float()[:, None]
        last = [[float(len(tapes[i].pictures) - 1)] for i in finalists]
        rows = torch.cat(
            (
                *numbers,
                sight.filter.position[who],
                sight.truth[0][who],
                to_sticks(sight.link.actions[who, 0]),
                *told,
                air,
                *late,
                torch.tensor(last, device=sim.device),
            ),
            -1,
        ).tolist()
        after = torch.where(book.finished.isnan(), math.inf, book.finished + AFTER_S)
        for i, row in zip(finalists, rows, strict=True):
            if book.failed[i].isnan() and now <= after[i]:
                tapes[i].rows.append(row)
            else:
                eyes.going[i] = False
        before = race.starts_of_laps[:, 0].clone()
        out = race.step(sticks)
        book.note(now + sim.stick_dt, before, out.done)
        if frame % 200 == 0:
            going = int(eyes.going.sum())
            took = time.monotonic() - started
            print(f"  {now:.0f} s flown, {going} still going, after {took:.0f} s", flush=True)
            if not going:
                break
    for film in films.values():
        film.close()
    return book, tapes


def _note_pictures(
    sight: FinalSight,
    finalists: list[int],
    tapes: dict[int, Tape],
    films: Mapping[int, BinaryIO],
    delay: Tensor,
) -> None:
    """Writes down the pictures that have just arrived, and what was found in them."""
    eyes = sight.eyes
    if not eyes.pictures or sight.found is None:
        return
    found, _ = sight.found
    who = torch.tensor([i for i in finalists if i in eyes.pictures], device=delay.device)
    view = View(*(x[who] for x in sight.truth), eyes.readout[who])
    c = find_joints(eyes.scene.pick(who), eyes.work.pick(who), view, eyes.lens.pick(who))
    ought = (c.seen[..., 0] & c.fair).cpu()
    for k, i in enumerate(who.tolist()):
        answers = found.spot[i][found.sure[i] > SURE].cpu()
        there, size = c.spot[k, :, 0].cpu()[ought[k]], c.size[k].cpu()[ought[k]]
        frame = len(tapes[i].rows)
        marks = matched(answers, there, size)
        tapes[i].pictures.append({"at": frame - int(delay[i]), "came": frame, "marks": marks})
        films[i].write(eyes.pictures[i].numpy().tobytes())
    eyes.pictures = {}


def told_of(tape: Tape) -> dict[str, list[list[float]]]:
    """The rows of a tape by the names of COLUMNS, short enough to send."""
    rows, at, out = np.array(tape.rows), 0, {}
    for name, wide in COLUMNS.items():
        part = rows[:, at : at + wide]
        out[name] = [
            [round(x, 4) for x in row] if wide > 1 else round(row[0], 4) for row in part.tolist()
        ]
        at += wide
    return out


def track_of(circuits: Circuits, circuit: str) -> dict[str, Any]:
    """What the page draws of a track, and how well it is known to have been flown."""
    pipes, joints = circuits.pipes[0], circuits.joints[0]
    gates = int(circuits.gates[0])
    return about(circuit) | {
        "pipes": pipes[pipes[:, 0, 2] < 1.0].tolist(),
        "joints": joints[joints[:, 2] < 1.0].tolist(),
        "middle": circuits.middle[0, :gates].tolist(),
        "across": circuits.across[0, :gates].tolist(),
        "upright": circuits.upright[0, :gates].tolist(),
        "guide": circuits.guide[0, ::4].tolist(),
    }


def best_run(
    pilot_folder: Path,
    circuit: str,
    out: Path,
    *,
    drones: int = 1000,
    finalists: int = 8,
    hall: Hall | None = None,
    device: str = "cuda",
    batch: int = 16,
) -> dict[str, Any]:
    """Finds the run and keeps it in the folder `out`, all but its film. Returns what the page is
    told."""
    pilot = PipePilot.newest([circuit], pilot_folder)
    if not pilot.by_camera:
        raise ValueError(f"{pilot.name} doesn't fly by camera, so there is nothing to see")
    circuits = load([circuit])
    given = Given(pilot.conditions, drone=pilot.drone, link=by_pictures, device=device)
    weights = pilot_folder / "pipes.pt"
    print(f"{drones} drones fly {LAPS} laps each.", flush=True)
    first = heats(Racers(weights, circuits, drones, replace(given, link=pilot.link)))
    clean = first.clean()
    chosen = clean[:finalists]
    if not chosen:
        raise ValueError(f"none of {drones} drones flew {LAPS} clean laps")
    typical = float(first.best[clean].median())
    print(f"{len(clean)} of them made it. The quickest {len(chosen)} fly again.", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    racers = Racers(weights, circuits, drones, given)
    book, tapes = final(racers, chosen, hall, out, batch)
    order = book.clean()
    if not order:
        raise ValueError(f"none of the {len(chosen)} finalists flew {LAPS} clean laps by camera")
    best = order[0]
    tape, crossings = tapes[best], book.crossings[best]
    raw = np.memmap(out / f"film-{best}.raw", np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)
    np.save(out / SEEN, raw)
    for i in chosen:
        (out / f"film-{i}.raw").unlink()

    sight = racers.pilot.link
    if not isinstance(sight, FinalSight):
        raise TypeError("the final is flown by drawn pictures")
    eyes, only = sight.eyes, torch.tensor([best], device=racers.race.sim.device)
    lens = {k: float(v) for k, v in vars(eyes.lens.pick(only)).items()}
    best_film.keep(out, eyes.scene.pick(only), eyes.work.pick(only), eyes.lens.pick(only))
    laps = [b - a for a, b in itertools.pairwise(crossings)][:LAPS]
    ended = int(book.ended_at[best])
    told = {
        "pilot": json.loads((pilot_folder / "pipes.json").read_text(encoding="utf-8"))["name"],
        "circuit": circuit,
        "track": track_of(circuits, circuit),
        "hall": hall.rooms.names[0] if hall else None,
        "drones": drones,
        "finished": len(clean),
        "typical_s": round(typical, 3),
        "finalists": len(chosen),
        "finalists_finished": len(order),
        "best_s": round(float(book.best[best]), 3),
        "best_laps": [ended - LAPS_TIMED + 1, ended],
        "laps": [round(lap, 3) for lap in laps],
        "crossings": [round(x, 3) for x in crossings[: LAPS + 1]],
        "written": time.time(),
        "dt": racers.race.sim.stick_dt,
        "lens": lens,
        "rows": told_of(tape),
        "pictures": tape.pictures,
    }
    save(out, told)
    return told


def save(folder: Path, told: dict[str, Any]) -> None:
    text = json.dumps(told, separators=(",", ":"), allow_nan=False)
    (folder / "run.json").write_text(text, encoding="utf-8")


def poses(told: dict[str, Any], times: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Position, attitude, velocity and rate of a kept run at these times, between its frames."""
    rows = told["rows"]
    at = (times / told["dt"]).clamp(0, len(rows["position"]) - 1)
    first = at.long().clamp(max=len(rows["position"]) - 2)
    share = (at - first)[:, None]

    def between(name: str) -> Tensor:
        x = torch.tensor(rows[name], dtype=torch.float32)
        a, b = x[first], x[first + 1]
        if name == "attitude":  # the same turn can be written in two ways
            b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
        return a + (b - a) * share

    attitude = between("attitude")
    attitude = attitude / attitude.norm(dim=-1, keepdim=True)
    return between("position"), attitude, between("velocity"), between("rate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pilot", type=Path, default=NEWEST, metavar="FOLDER")
    parser.add_argument("--name", help="of the folder in runs/best to keep it in")
    parser.add_argument("--circuit", choices=circuit_names(), default="track1")
    parser.add_argument("--drones", type=int, default=1000)
    parser.add_argument("--finalists", type=int, default=8, help="that fly again by camera")
    parser.add_argument("--rooms", type=Path, help="real rooms, as `air65 rooms` makes them")
    parser.add_argument("--hall", default="crossfit_gym", help="which of them")
    parser.add_argument("--hall-size", type=float, default=1.35, help="times as large as it is")
    parser.add_argument("--hall-turn", type=float, default=2.2, metavar="RAD")
    parser.add_argument("--batch", type=int, default=16, help="pictures drawn at once")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draw", type=Path, metavar="FOLDER", help="only draw this kept run")
    parser.add_argument("--no-film", action="store_true", help="and leave the drawing for later")
    best_film.add_options(parser)
    args = parser.parse_args()
    look = best_film.look_from(args)
    if args.draw:
        folder = args.draw
        told = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    else:
        hall = None
        if args.rooms:
            hall = Hall.of(args.rooms, args.hall, args.hall_size, args.hall_turn)
        name = args.name or f"{args.pilot.resolve().name}-{args.circuit}"
        folder = KEPT / name
        told = best_run(
            args.pilot,
            args.circuit,
            folder,
            drones=args.drones,
            finalists=args.finalists,
            hall=hall,
            device=args.device,
            batch=args.batch,
        )
        print(f"The best three laps in a row took {told['best_s']:.2f} s. It is in {folder}.")
    if not args.no_film:
        seconds = (len(told["rows"]["position"]) - 1) * told["dt"]
        times = torch.arange(int(seconds * look.hz)) / look.hz
        told["film"] = best_film.draw(folder, poses(told, times), told, look, args.device)
        save(folder, told)


if __name__ == "__main__":
    main()
