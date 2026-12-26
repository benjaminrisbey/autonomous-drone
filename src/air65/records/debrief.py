"""What happened in a flight, from its log, and how that compares with the simulator and other
flights.

    air65 debrief logs/a.jsonl                       numbers and events
    air65 debrief logs/simulated.jsonl logs/real.jsonl    two flights side by side
    air65 debrief logs/a.jsonl --page a.html         a page that replays it
    air65 debrief logs/a.jsonl --again               what today's filter makes of it

The numbers about the simulator come from flying the simulated Air65 from many moments of
the flight, for 0.3 s each, on the sticks that were sent then. Where it ends up elsewhere than the
log says, the drone and the simulator differ. How strong the drone is has a line of its own, and is
allowed for here. They mean the same for a simulated and a real flight, so a simulated one shows
what is normal.
"""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor

from air65.navigation.estimator import Filter
from air65.physics import quat
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.policy import to_sticks
from air65.tracks.course import FAR_BELOW_M, MAX_GATES, Room, Tracks
from air65.vision.camera import Lens
from air65.vision.detector import Found

from .flightlog import Flight, Record, read
from .pages import filled

PAGE = Path(__file__).with_name("flight.html")
WARM_UP, AHEAD, EVERY = 20, 30, 10  # frames: before each trial, of each trial, and between them
FLYING_M = 0.3  # trials start above this height, away from the floor
MOST_CORNERS = 40
SENT = 12  # actions the filter was shown, in logs that don't say
SHOW_EVERY = 2  # frames for each one on the page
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
    start = torch.arange(WARM_UP, len(frames) - AHEAD, EVERY)
    up = -place[:, 2] > FLYING_M
    # A gap in the log would look like a slow drone.
    steady = times(frames).diff() < 1.5 * dt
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
    sim = Sim(AIR65, len(start), stick_hz=1 / dt)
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
    maps = flight.maps
    if flight.start["filter"]["own_map"]:
        whole = [m for m in maps if m.get("whole")]
        gates = sum(whole[-1]["flown"]) if whole else 0
    else:
        gates = len(maps[-1]["gates"]) if maps else 0
    if not gates:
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
        "Longest gap between sticks, ms": t.diff().max().item() * 1000 if len(t) > 1 else math.nan,
        "Pictures a second": len(pictures) / seconds if seconds else math.nan,
        "Longest gap between pictures, ms": flight.longest_wait * 1000,
        "Times the video was lost": events.count("video lost"),
        "Times it saw no gates": events.count("no gates seen"),
        "Corners in a picture": corners / len(pictures) if pictures else math.nan,
        "Of those, fit its map, %": (
            100 * sum(p["fitted"] for p in pictures) / corners if corners else math.nan
        ),
        "Delay, camera to drone obeying, ms": (
            (flight.start["filter"]["expected"] + delay) * dt * 1000
        ),
        "Stronger than a typical Air65, %": 100 * math.expm1(_middle(column(late, "strength"))),
    }
    apart = against_simulator(flight)
    out |= {
        "Simulator after 0.3 s, off by, cm": apart["place_cm"],
        "Simulator after 0.3 s, off by, m/s": apart["speed_mps"],
        "Simulator after 0.3 s, off by, degrees": apart["tilt_deg"],
        "Slows down more than it, m/s²": apart["slows_mps2"],
        "Pulls up more than it, m/s²": apart["pulls_mps2"],
    }
    if "truth" in frames[0]:
        true = [f["truth"] for f in frames]
        off = (column(frames, "position") - column(true, "position")).norm(dim=-1)
        out["Error of its position, cm"] = _middle(off) * 100
    return out


def tracks_of(room: Room, gates: list[list[float] | None]) -> Tracks:
    far = [0.0, 0.0, FAR_BELOW_M, 0.0]
    rows = torch.tensor([g or far for g in gates] + [far] * (MAX_GATES - len(gates)))
    return Tracks(room, rows[None, :, :3], rows[None, :, 3], torch.tensor([len(gates)]))


@torch.no_grad()
def again(flight: Flight) -> list[Record]:
    """Shows the logged pictures and sticks to today's filter. Returns what it believes in each
    frame, so that a change to the filter can be tried on flights that have already been flown."""
    start, room = flight.start["filter"], Room(**flight.start["room"])
    own = start["own_map"]
    f = Filter(1, "cpu", room, Lens(), start["readout_s"], own_map=own)
    one = torch.ones(1, dtype=torch.bool)
    began = {k: torch.tensor(v)[None] for k, v in start["began"].items()}
    f.reset(one, began["position"], began["velocity"], began["attitude"], began["charge"])
    sent = torch.zeros(1, start.get("sent", SENT), 4)
    gates = None if own else tracks_of(room, flight.maps[0]["gates"])
    out: list[Record] = []
    picture = None
    for record in flight.records:
        kind = record["kind"]
        if kind == "picture":
            picture = record
        elif kind == "map" and own:
            f.keep(torch.tensor(record["flown"])[None])
            f.finish_map(torch.tensor([record["whole"]]))
        elif kind == "frame":
            f.predict(sent, start["expected"], moving=one * (len(out) > start["wait"]))
            if picture:
                corners = picture["corners"][:MOST_CORNERS]
                rows = torch.zeros(1, MOST_CORNERS, 5)
                if corners:
                    rows[0, : len(corners)] = torch.tensor(corners)
                f.correct(Found(rows[..., :2], rows[..., 2:4], rows[..., 4]), gates, one)
                picture = None
            f.read_voltage(torch.tensor([record["volts"]]))
            out.append(
                {
                    "position": f.position[0].tolist(),
                    "velocity": f.velocity[0].tolist(),
                    "attitude": f.attitude[0].tolist(),
                    "strength": f.strength[0].item(),
                    "delay": f.delay[0].item(),
                }
            )
            action = torch.tensor(record["action"])
            sent = torch.cat((action.view(1, 1, 4), sent[:, :-1]), 1)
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
    if what == "crash":
        return f"crash: hit {more['into']} at {more['speed']:.1f} m/s"
    if what == "home":
        return "it stands beside its mark, and will land there"
    if "after_s" in more:
        return f"{what}, after {more['after_s']:.2f} s"
    if "speed" in more:
        return f"{what} at {more['speed']:.1f} m/s"
    return what


def page(flight: Flight) -> str:
    """One file that replays the flight, with no server."""
    frames = flight.frames

    def track(name: str, rows: list[Record], digits: int = 3) -> list[list[float]]:
        return [[round(v, digits) for v in r[name]] for r in rows]

    some = frames[::SHOW_EVERY]
    data = {
        "name": flight.path.stem,
        "source": flight.start["source"],
        "room": flight.start["room"],
        "t": [f["t"] for f in some],
        "phase": [f["phase"] for f in some],
        "position": track("position", some),
        "attitude": track("attitude", some, 4),
        "velocity": track("velocity", some, 2),
        "sticks": track("sticks", some, 2),
        "volts": [round(f["volts"], 2) for f in some],
        "truth": track("position", [f["truth"] for f in some]) if "truth" in frames[0] else None,
        "pictures": [
            {
                "t": p["t"],
                "fitted": p["fitted"],
                "corners": [[round(v, 2) for v in c] for c in p["corners"]],
            }
            for p in flight.pictures
        ],
        "maps": [{"t": m["t"], "gates": [g for g in m["gates"] if g]} for m in flight.maps],
        "events": [{"t": e["t"], "what": e["what"], "says": describe(e)} for e in flight.events],
        "numbers": [[k, _rounded(v)] for k, v in numbers(flight).items()],
    }
    return filled(PAGE, FLIGHT=data)


def _rounded(value: float | str) -> float | str | None:
    """As the page shows it. A number that is none, such as the typical lap of a flight without a
    lap, is left out: JSON has no way to write it."""
    if isinstance(value, float):
        return round(value, 2) if math.isfinite(value) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--page", type=Path, metavar="FILE", help="write a page that replays it")
    parser.add_argument("--again", action="store_true", help="show the flight to today's filter")
    args = parser.parse_args()
    if len(args.logs) > 1 and (args.page or args.again):
        parser.error("--page and --again take one log")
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
        new = again(flight)
        off = (column(new, "position") - column(flight.frames, "position")).norm(dim=-1) * 100
        print(
            f"\nToday's filter puts the drone {_middle(off):.2f} cm from where it thought it was "
            f"in flight (typically), and at most {off.max():.2f} cm."
        )
        if "truth" in flight.frames[0]:
            true = column([f["truth"] for f in flight.frames], "position")
            was = (column(flight.frames, "position") - true).norm(dim=-1) * 100
            now = (column(new, "position") - true).norm(dim=-1) * 100
            print(f"Its typical error is {_middle(now):.2f} cm, and was {_middle(was):.2f} cm.")
    if args.page:
        args.page.write_text(page(flight), encoding="utf-8")
        print(f"\nOpen {args.page} in a browser to replay it.")


if __name__ == "__main__":
    main()
