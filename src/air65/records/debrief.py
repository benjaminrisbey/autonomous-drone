"""What happened in a flight, from its log, and how that compares with the simulator and other
flights.

    air65 debrief logs/a.jsonl                            numbers and events
    air65 debrief logs/stand-in.jsonl logs/real.jsonl     two flights side by side
    air65 debrief logs/a.jsonl --again                    what today's filter makes of it

The numbers about the simulator come from flying the drone that the pilot reckoned with, simulated,
from many moments of the flight, for 0.3 s each, on the sticks that were sent then. Where it ends up
elsewhere than the log says, the drone and the simulator differ. How strong the drone is has a line
of its own, and is allowed for here. They mean the same for a simulated and a real flight, so a simulated one shows
what is normal.
"""

import argparse
import math
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from air65.navigation.estimator import Filter
from air65.navigation.sight import JOINT_OFF_M
from air65.physics import quat
from air65.physics.sim import Sim
from air65.pilots.policy import to_sticks
from air65.tracks.circuit import load
from air65.vision.detector import Found

from .flightlog import Flight, Record, read
from .known import drone_in, lens_in

WARM_UP, AHEAD, EVERY = 20, 30, 10  # frames: before each trial, of each trial, and between them
FLYING_M = 0.3  # trials start above this height, away from the floor
MOST_ANSWERS = 32  # in a picture
SENT = 12  # actions the filter was shown, in logs that don't say
# Events that don't end a flight. If one of these is the last, nobody wrote down how it ended.
GOING_ON = (
    "phase",
    "gate",
    "video lost",
    "video back",
    "no gates seen",
    "gates seen",
    "gates seen again",
    "home",
    "end of recording",
)


def column(rows: list[Record], name: str) -> Tensor:
    return torch.tensor([r[name] for r in rows], dtype=torch.float32)


def times(rows: list[Record]) -> Tensor:
    """In float64, because a real flight's clock may have run for days, and float32 would then lose
    the 10 ms from one frame to the next."""
    return torch.tensor([r["t"] for r in rows], dtype=torch.float64)


def left(frames: list[Record]) -> Tensor:
    """When the sticks of each frame really left, which older logs don't say."""
    late = [r.get("late", 0.0) for r in frames]
    return times(frames) + torch.tensor(late, dtype=torch.float64)


def _middle(values: Tensor) -> float:
    return values.median().item() if len(values) else math.nan


def in_force(flight: Flight) -> Tensor:
    """The sticks (frames, 4) that the filter's belief in each frame rests on."""
    frames = flight.frames
    actions = column(frames, "action")
    told = flight.start["filter"]
    at = told["expected"] + column(frames, "delay")
    at = at.clamp(0, told.get("sent", SENT) - 1.001)
    age = torch.arange(len(frames)) - 1 - at  # the newest one it knew of was the frame before's
    low = age.floor()
    share = (age - low)[:, None]
    # Before the first one, all zeros had been sent.
    actions = torch.cat((torch.zeros(1, 4), actions))
    older, newer = (actions[(low.long() + 1 + i).clamp(min=0)] for i in (0, 1))
    return to_sticks(newer * share + older * (1 - share))


def against_simulator(flight: Flight) -> dict[str, float]:
    """How far the simulated drone gets from the logged one in 0.3 s, and what it lacks."""
    frames = flight.frames
    place, velocity, attitude, rate, strength, charge = (
        column(frames, name)
        for name in ("position", "velocity", "attitude", "rate", "strength", "charge")
    )
    dt = flight.start["stick_dt"]
    start = torch.arange(WARM_UP, max(WARM_UP, len(frames) - AHEAD), EVERY)
    up = -place[:, 2] > FLYING_M
    # A gap in the log would look like a slow drone.
    steady = left(frames).diff() < 1.5 * dt
    steady = torch.cat((steady, steady[-1:])) if len(frames) > 1 else up
    fine = torch.tensor(
        [bool((up & steady)[i - WARM_UP : i + AHEAD + 1].all()) for i in start.tolist()],
        dtype=torch.bool,
    )
    start = start[fine]
    names = ("place_cm", "speed_mps", "tilt_deg", "slows_mps2", "pulls_mps2")
    if not len(start):
        return dict.fromkeys(names, math.nan)

    sticks = in_force(flight)
    sim = Sim(drone_in(flight), len(start), stick_hz=1 / dt)
    sim.set_mass(sim.quad.mass_kg * torch.exp(-strength[start]))
    before = start - WARM_UP
    everyone = torch.ones(len(start), dtype=torch.bool)
    sim.reset(everyone, place[before], velocity[before], attitude[before], charge[before])
    # First the motors and the flight controller get going. Then it starts from where the log says.
    for k in range(1, WARM_UP + 1):
        sim.step(sticks[before + k])
    sim.position, sim.velocity = place[start], velocity[start]
    sim.attitude, sim.rate = attitude[start], rate[start]
    sim.crashed = torch.zeros_like(sim.crashed)
    for k in range(1, AHEAD + 1):
        sim.step(sticks[start + k])
    end = start + AHEAD
    fine = ~sim.crashed
    missing = (velocity[end] - sim.velocity) / (AHEAD * dt)  # m/s^2 that the simulator lacks
    halfway = start + AHEAD // 2
    along = velocity[halfway]
    along = along / along.norm(dim=-1, keepdim=True).clamp(min=0.1)
    top = quat.rotate(attitude[halfway], torch.tensor([0.0, 0.0, -1.0]).expand(len(start), 3))
    values = (
        (place[end] - sim.position).norm(dim=-1) * 100,
        (velocity[end] - sim.velocity).norm(dim=-1),
        quat.degrees_between(sim.attitude, attitude[end]),
        -(missing * along).sum(-1),
        (missing * top).sum(-1),
    )
    return {name: _middle(v[fine]) for name, v in zip(names, values, strict=True)}


def _ended(flight: Flight) -> str:
    last = flight.events[-1] if flight.events else {"what": "end of recording"}
    if last["what"] in GOING_ON:
        return "still flying"
    return f"hit {last['into']}" if "into" in last else last["what"]


def of_laps(starts: list[float], flight: Flight) -> list[float]:
    """Those of the times at gate 1 that begin or end a lap that was planned. After its laps a
    drone may come through there once more on its way back."""
    planned = flight.start.get("laps")
    return starts[: planned + 1] if planned else starts


def _laps(flight: Flight) -> list[float]:
    """Seconds for each lap: from the first gate passed to the same one again."""
    if not (gates := len(flight.maps[-1]["gates"]) if flight.maps else 0):
        return []
    passed = [e["t"] for e in flight.events if e["what"] == "gate"]
    return [b - a for a, b in pairwise(of_laps(passed[::gates], flight))]


def numbers(flight: Flight) -> dict[str, float | str]:
    """What there is to compare between flights."""
    frames, pictures = flight.frames, flight.pictures
    if not frames:
        raise ValueError(f"{flight.path} ends before the flight begins")
    t = times(frames)
    dt = flight.start["stick_dt"]
    seconds = (t[-1] - t[0]).item()
    speed = column(frames, "velocity").norm(dim=-1)
    laps = _laps(flight)
    corners = sum(len(p["corners"]) for p in pictures)
    # The filter takes a second or so to learn these two.
    late = frames[len(frames) // 4 :]
    delay = _middle(column(late, "delay"))
    events = [e["what"] for e in flight.events]
    out: dict[str, float | str] = {
        "Came from": flight.start["source"],
        "Ended": _ended(flight),
        "Length, s": seconds,
        "Laps": len(laps),
        "Typical lap, s": _middle(torch.tensor(laps)),
        "Top speed, m/s": speed.max().item(),
        "Battery at the end, V": frames[-1]["volts"],
        "Longest gap between sticks, ms": (
            left(frames).diff().max().item() * 1000 if len(t) > 1 else math.nan
        ),
        "Pictures a second": len(pictures) / seconds if seconds else math.nan,
        "Longest gap between pictures, ms": flight.longest_wait * 1000,
        "Times the video was lost": events.count("video lost"),
        "Times it saw no gates": events.count("no gates seen"),
        "Joints in a picture": corners / len(pictures) if pictures else math.nan,
        "Of those, fit its map, %": (
            100 * sum(p["fitted"] for p in pictures) / corners if corners else math.nan
        ),
        "Delay, camera to drone obeying, ms": (
            (flight.start["filter"]["expected"] + delay) * dt * 1000
        ),
        "Stronger than its pilot reckoned, %": 100 * math.expm1(_middle(column(late, "strength"))),
    }
    apart = against_simulator(flight)
    out |= {
        "Simulator after 0.3 s, off by, cm": apart["place_cm"],
        "Simulator after 0.3 s, off by, m/s": apart["speed_mps"],
        "Simulator after 0.3 s, off by, degrees": apart["tilt_deg"],
        "Slows down more than it, m/s²": apart["slows_mps2"],
        "Pulls up more than it, m/s²": apart["pulls_mps2"],
    }
    return out


def takes_off(flight: Flight) -> float:
    """When its pilot stopped looking where it stands, s: before, nothing shows how it flies."""
    phases = [e for e in flight.events if e["what"] == "phase" and e["to"] != "look"]
    return phases[0]["t"] if phases else 0.0


def newest_first(action: Sequence[float], before: Tensor) -> Tensor:
    """What each of n drones was sent lately, (n, k, 4), once this was sent too."""
    return torch.cat((torch.tensor(action).expand(len(before), 1, 4), before[:, :-1]), 1)


def shown(picture: Record, n: int) -> Found:
    """What was found in a logged picture, as n filters get it."""
    rows, answers = torch.zeros(MOST_ANSWERS, 5), picture["corners"][:MOST_ANSWERS]
    if answers:
        rows[: len(answers)] = torch.tensor(answers)
    rows = rows.expand(n, -1, -1)
    return Found(rows[..., :2], rows[..., 2:4], rows[..., 4])


def between_frames(picture: Record, flight: Flight, n: int) -> Tensor | None:
    """How long after the moment that the filter then thought about a logged picture was taken, s,
    for n filters. None if the log doesn't say when that was."""
    if (taken := picture.get("taken")) is None or not math.isfinite(taken):
        return None
    moment = picture["t"] - flight.start["filter"]["wait"] * flight.start["stick_dt"]
    return torch.full((n,), taken - moment)


def joints_of(flight: Flight) -> tuple[Tensor, float]:
    """Where the pilot took the joints to be (1, joints, 3), and how exact it took that to be."""
    if not (circuit := flight.start.get("circuit")):
        raise ValueError(f"{flight.path.name} doesn't say which pipes it was flown through")
    told = flight.start["filter"]
    # Older logs don't say either: then they were where the plan has them.
    joints = torch.tensor(told["joints"])[None] if "joints" in told else load([circuit]).joints
    return joints, told.get("map_m", JOINT_OFF_M)


@torch.no_grad()
def again(flight: Flight) -> list[Record]:
    """Shows the logged pictures and sticks to today's filter, from just before it took off, with
    the lens and the drone that the pilot reckoned with. Returns what it believes in each frame from
    then on, so that a change to the filter can be tried on flights that have already been flown."""
    start, began = flight.start["filter"], takes_off(flight)
    joints, map_m = joints_of(flight)
    f = Filter(
        1,
        "cpu",
        lens_in(flight),
        start["readout_s"],
        drone_in(flight),
        map_m=map_m,
        points=joints.shape[1],
    )
    one = torch.ones(1, dtype=torch.bool)
    sent = torch.zeros(1, start.get("sent", SENT), 4)
    out: list[Record] = []
    picture = None
    for record in flight.records:
        if record["kind"] == "picture":
            picture = record
        if record["kind"] != "frame":
            continue
        if record["t"] < began or not out:  # what the pilot believed just before is the start
            place, speed, attitude = (
                torch.tensor(record[k])[None] for k in ("position", "velocity", "attitude")
            )
            f.reset(one, place, speed, attitude, torch.tensor([record["charge"]]))
            out = [record]
        else:
            f.predict(sent, start["expected"], moving=one)
            if picture:
                f.correct_by_points(
                    shown(picture, 1), joints, one, between_frames(picture, flight, 1)
                )
            out.append(
                {
                    "position": f.position[0].tolist(),
                    "velocity": f.velocity[0].tolist(),
                    "attitude": f.attitude[0].tolist(),
                    "strength": f.strength[0].item(),
                    "delay": f.delay[0].item(),
                }
            )
        if math.isfinite(record["volts"]):
            f.read_voltage(torch.tensor([record["volts"]]))
        picture = None
        sent = newest_first(record["action"], sent)
    return out


def _table(flights: list[Flight]) -> str:
    each = [numbers(f) for f in flights]
    names = list(dict.fromkeys(name for one in each for name in one))

    def cell(value: float | str | None) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    rows = [["", *(f.path.stem for f in flights)]] if len(flights) > 1 else []
    rows += [[name, *(cell(one.get(name)) for one in each)] for name in names]
    wide = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(
            [row[0].ljust(wide[0]), *(v.rjust(w) for v, w in zip(row[1:], wide[1:], strict=True))]
        )
        for row in rows
    )


def describe(event: Record) -> str:
    more = {k: v for k, v in event.items() if k not in ("kind", "t", "what", "position")}
    what = event["what"]
    if what == "phase":
        return more["to"]
    if what == "gate":
        return f"gate {more['passed']}"
    if what == "home":
        return "it stands beside its mark, and will land there"
    if "after_s" in more:
        return f"{what}, after {more['after_s']:.2f} s"
    if "speed" in more:
        return f"{what} at {more['speed']:.1f} m/s"
    return what


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--again", action="store_true", help="show the flight to today's filter")
    args = parser.parse_args()
    if len(args.logs) > 1 and args.again:
        parser.error("--again takes one log")
    torch.set_num_threads(4)
    flights = [read(path) for path in args.logs]
    print(_table(flights))
    if len(flights) > 1:
        return
    flight = flights[0]
    print()
    for event in flight.events:
        print(f"{event['t']:8.2f} s  {describe(event)}")
    if args.again:
        try:
            new = again(flight)
        except ValueError as error:
            sys.exit(str(error))
        was = column(flight.frames[-len(new) :], "position")
        off = (column(new, "position") - was).norm(dim=-1) * 100
        print(
            f"\nToday's filter puts the drone {_middle(off):.2f} cm from where it thought it was "
            f"in flight (typically), and at most {off.max():.2f} cm."
        )


if __name__ == "__main__":
    main()
