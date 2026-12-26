"""Corrects the simulator's numbers for one real drone, from the logs of its flights.

    air65 fit logs/*_real_*.jsonl --setup my-drone.toml

prints how strong its motors are, how much the air holds it back, how its lens looks at the world
and so on, as lines to paste into the setup file. The rehearsal before each flight then flies that
drone, and `--tune my-drone.toml` trains with it.

Many copies of the filter, each with slightly other numbers, are shown the same pictures and sticks.
The numbers that foresaw best where things would be in each next picture win. What a flight can't
tell stays as it was: a slow lap says little about drag, for example.
"""

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.hardware.setup import Setup
from air65.navigation.estimator import Filter
from air65.navigation.matching import nearest
from air65.navigation.slopes import DELAY, DRAG, STRENGTH, InPicture
from air65.physics.params import Drone, Value
from air65.physics.sim import cell_voltage
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import Found

from .debrief import between_frames, joints_of, newest_first, shown, takes_off
from .flightlog import Flight, read

# How likely an answer is that belongs to nothing: it can be anywhere in the picture.
ANYWHERE = -math.log(WIDTH * HEIGHT)
VOLTS_EVERY, VOLTS_OFF = 20, 0.15  # frames, and the typical error of the voltage it reports
CUT_S = 2.5  # left out before the end of a flight that went wrong
# The errors in picture after picture are alike, as the joints aren't quite where the plan has them.
# So this many pictures only tell as much as one would without that. With this number, simulated
# drones are as far off as it says they may be.
ALIKE = 20
SETTLED = 150  # frames until the pilot knows how strong its drone is
THROWS, COPIES, KEPT, PARABOLAS = 10, 128, 20, 2  # rounds, copies in each, and the best of them
WIDEST, NARROWEST = 0.4, 0.02  # how far apart the copies are, in what each number may be off by
# And round the top, to see how steep it is. From closer up there would only be small bumps.
ROUND_TOP = 0.1


@dataclass(frozen=True)
class Number:
    """One thing to find out. `off` is how far from our estimate it may well be: a share of it for
    a drone's numbers, or else in its own unit."""

    name: str
    off: float
    part: str  # quad, battery, lens or delay
    fields: tuple[str, ...] = ()

    @property
    def share(self) -> bool:
        return self.part in ("quad", "battery")


NUMBERS = (
    Number("max_thrust_n", 0.2, "quad"),
    Number("command_exponent", 0.08, "quad"),
    Number("motor_tau_s", 0.4, "quad"),
    Number("drag_area", 0.5, "quad", ("drag_area_x", "drag_area_y", "drag_area_z")),
    Number("rotor_drag_ns_per_m", 0.5, "quad"),
    Number("resistance_ohm", 0.5, "battery"),
    Number("motor_full_current_a", 0.25, "battery"),
    Number("tilt_deg", 3.0, "lens"),
    Number("diagonal_deg", 6.0, "lens"),
    Number("middle_x", 4.0, "lens"),
    Number("middle_y", 4.0, "lens"),
    Number("loop_s", 0.03, "delay"),
)


# What a flight has to be allowed to change to find out how late the drone obeys.
FOR_DELAY = ("max_thrust_n", "tilt_deg", "loop_s")


@dataclass(frozen=True)
class Guess:
    """A drone, its lens, and how long it takes from sending it sticks to seeing in the video what
    they did. Every number may be a tensor with one value for each copy."""

    drone: Drone[Value]
    lens: Lens
    loop_s: float | Tensor

    def moved(self, by: Tensor) -> "Guess":
        """`by` (n, NUMBERS) says how far off each copy's numbers are, in units of `off`."""
        parts = {"quad": self.drone.quad, "battery": self.drone.battery, "lens": self.lens}
        loop_s = self.loop_s
        for number, far in zip(NUMBERS, by.unbind(-1), strict=True):
            if number.part == "delay":
                loop_s = loop_s + number.off * far
                continue
            old = parts[number.part]
            if old is None:
                continue
            for name in number.fields or (number.name,):
                value = getattr(old, name)
                off = number.off * far
                new = value * torch.exp(off) if number.share else value + off
                old = replace(old, **{name: new})
            parts[number.part] = old
        drone = replace(self.drone, quad=parts["quad"], battery=parts["battery"])
        return Guess(drone, parts["lens"], loop_s)


class Judge(Filter):
    """A filter that keeps the numbers it is given, and adds up how well they foresaw each picture:
    the logarithm of how likely it was."""

    def __init__(self, n: int, guess: Guess, readout_s: float, map_m: float) -> None:
        super().__init__(n, "cpu", guess.lens, readout_s, guess.drone, map_m=map_m)
        for known in (STRENGTH, DELAY, DRAG):
            self.start[known] = self.drift[known] = 0.0
        self.likely = torch.zeros(n)

    @override
    def whose(
        self, found: Found, spot: Tensor, usable: Tensor, shared: Tensor, noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        """By where it foresaw the points: to suppose anything else would excuse a bad guess."""
        inside = ((spot >= 0) & (spot < spot.new_tensor([WIDTH, HEIGHT]))).all(-1)
        return nearest(found, spot, inside & usable, self._spread(shared, noise))

    @override
    def _update(
        self, errors: InPicture, off: Tensor, weight: Tensor, cov: Tensor
    ) -> tuple[Tensor, Tensor]:
        move, new = super()._update(errors, off, weight, cov)
        h = errors.slopes.whole(cov.shape[1])
        hw = h * weight[..., None, None]
        info = torch.einsum("nkpi,nkpj->nij", hw, h)
        pull = torch.einsum("nkpi,nkp->ni", hw, off)
        misfit = (weight * off.square().sum(-1)).sum(-1) - (pull * move).sum(-1)
        spread = torch.linalg.slogdet(self.eye + cov @ info)[1]
        paired = weight > 0
        each = torch.log(weight.clamp(min=1e-9) / (2 * math.pi)) - ANYWHERE
        each = torch.where(paired, each, 0.0)
        self.likely = self.likely + each.sum(-1) - 0.5 * (misfit + spread)
        return move, new


def loop_of(flight: Flight, late: float | Tensor = 0.0) -> float | Tensor:
    """How long the loop is if the drone obeyed this many frames later than its pilot expected."""
    start = flight.start
    sticks = start["filter"]["expected"] - start["filter"]["wait"] + late
    return start["late_s"] + sticks * start["stick_dt"]


def _full(volts: float) -> float:
    """The charge that a resting battery of this voltage has."""
    charge = torch.linspace(0, 1, 501)
    return charge[(cell_voltage(charge) - volts).abs().argmin()].item()


def _useful(flight: Flight) -> float:
    """Until when the log can be believed, s."""
    end = flight.frames[-1]["t"]
    ends = [e for e in flight.events if e["what"] == "phase" and e["to"] == "motors off"]
    return ends[0]["t"] if ends else end - CUT_S


@torch.no_grad()
def how_likely(flight: Flight, guess: Guess, n: int) -> Tensor:
    """How likely each of n copies found this flight, as a logarithm (n,)."""
    start, end = flight.start["filter"], _useful(flight)
    everyone = torch.ones(n, dtype=torch.bool)
    joints, map_m = joints_of(flight)
    joints = joints.expand(n, -1, -1)
    judge = Judge(n, guess, start["readout_s"], map_m)

    began = takes_off(flight)
    first = next(frame for frame in flight.frames if frame["t"] >= began)
    place, attitude = (torch.tensor(first[k]).expand(n, -1) for k in ("position", "attitude"))
    charge = torch.full((n,), _full(first["volts"]))
    judge.reset(everyone, place, torch.zeros_like(place), attitude, charge)
    # The delay is told to the filter as what to expect: a delay of its own it would keep near that.
    late = (torch.as_tensor(guess.loop_s) - loop_of(flight)) / flight.start["stick_dt"]
    expected = (start["expected"] + late.expand(n)).clamp(min=0.0)
    longest = max(start["sent"], math.ceil(expected.max().item()) + 2)
    sent, picture, k = torch.zeros(n, longest, 4), None, 0
    for record in flight.records:
        if record.get("t", 0.0) < began:
            if record["kind"] == "frame":  # the last of these are in force after it was let go
                sent = newest_first(record["action"], sent)
            continue
        if record.get("t", 0.0) > end:
            break
        if record["kind"] == "picture":
            picture = record
        if record["kind"] != "frame":
            continue
        judge.predict(sent, expected, moving=everyone & (k > start["wait"]))
        if picture:
            judge.correct_by_points(
                shown(picture, n), joints, everyone, between_frames(picture, flight, n)
            )
            picture = None
        if k % VOLTS_EVERY == 0 and judge.model.battery is not None:
            off = (judge.model.voltage - record["volts"]) / VOLTS_OFF
            judge.likely = judge.likely - 0.5 * off.square()
        sent = newest_first(record["action"], sent)
        k += 1
    return judge.likely


@dataclass(frozen=True)
class Answer:
    guess: Guess
    moved: Tensor  # (NUMBERS,), from the first guess, in units of `off`
    unsure: Tensor  # (NUMBERS,), the typical error of that; 1 is no better than before


def _parabola(points: Tensor, height: Tensor) -> tuple[Tensor, Tensor]:
    """The top of the parabola that fits the heights of these points (n, size) best, the highest
    ones above all, and its covariance if the heights are logarithms of a likelihood."""
    size = points.shape[1]
    i, j = torch.triu_indices(size, size)
    middle, apart = points.mean(0), points.std(0)
    x = (points - middle) / apart
    terms = torch.cat((torch.ones(len(x), 1), x, x[:, i] * x[:, j]), 1).double()
    weight = ((height - height.max()) / 2).exp().double()
    found = torch.linalg.lstsq(terms * weight[:, None], height * weight).solution
    slope, bend = found[1 : size + 1], torch.zeros(size, size).double()
    bend[i, j] = found[size + 1 :]
    slope, bend = slope / apart, (bend + bend.T) / (apart[:, None] * apart)
    # Where it isn't a hill, it is taken to be one as wide as what we knew before.
    steep, axes = torch.linalg.eigh(-bend)
    cov = axes @ torch.diag(1 / steep.clamp(min=1.0)) @ axes.T
    return (middle + cov @ slope).to(points), cov.to(points)


def best(
    score: Callable[[Tensor], Tensor], start: Tensor, say: Callable[[str], None], seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Where `score`, of many points (n, size) at once, is highest, and the typical error of that if
    it is the logarithm of a likelihood.

    Far from the top it is anything but smooth, as a filter with wrong numbers loses its way. So
    first it throws points around the best of the last ones, closer and closer. Then it fits a
    parabola to points round the best one, and goes to its top."""
    random, size = torch.Generator().manual_seed(seed), len(start)
    middle, apart = start, torch.full((size,), WIDEST)
    top, highest = start, -math.inf
    for turn in range(THROWS):
        points = middle + apart * torch.randn(COPIES, size, generator=random)
        points[0], points[1] = middle, top
        height = score(points)
        order = height.argsort(descending=True)[:KEPT]
        if height[order[0]] > highest:
            top, highest = points[order[0]], height[order[0]].item()
        before, middle = middle, points[order].mean(0)
        # For as long as it is on its way somewhere, it goes on looking at least so far ahead.
        apart = points[order].std(0).maximum((middle - before).abs()).clamp(min=NARROWEST)
        say(f"{turn + 1} of {THROWS + PARABOLAS}: {highest:.1f}")

    enough = max(COPIES, 3 * (size + 1) * (size + 2) // 2)  # three for each term of a parabola
    was = top
    for turn in range(PARABOLAS):
        was = top
        points = top + ROUND_TOP * torch.randn(enough, size, generator=random)
        points[0] = top
        height = score(points)
        there, cov = _parabola(points, height)
        step = (there - top).clamp(-2 * ROUND_TOP, 2 * ROUND_TOP)
        parts = torch.tensor([1.0, 0.5, 0.25])[:, None]
        tries = torch.cat((top + parts * step, points[height.argmax()][None]))
        heights = score(tries)
        if heights.max() > height[0]:
            top, highest = tries[heights.argmax()], heights.max().item()
        say(f"{THROWS + turn + 1} of {THROWS + PARABOLAS}: {highest:.1f}")
    # Where it still moves, it can't be surer than that.
    return top, cov.diagonal().sqrt().maximum((top - was).abs())


def first_guess(flights: Sequence[Flight], guess: Guess) -> Tensor:
    """What the pilot itself found out while it flew, in units of `off`."""

    def middle(name: str, flight: Flight) -> float:
        return torch.tensor([f[name] for f in flight.frames[SETTLED:]]).median().item()

    start = torch.zeros(len(NUMBERS))
    start[0] = sum(middle("strength", f) for f in flights) / len(flights) / NUMBERS[0].off
    loops = [loop_of(f, middle("delay", f)) for f in flights]
    start[-1] = (sum(loops) / len(loops) - guess.loop_s) / NUMBERS[-1].off
    return start


def _tells_enough(flight: Flight) -> None:
    """Raises a ValueError for one that nothing can be learned from."""
    if "late_s" not in flight.start:
        raise ValueError(f"{flight.path.name} wasn't flown over a radio: it doesn't say how late")
    if len(flight.frames) <= SETTLED:
        raise ValueError(f"{flight.path.name} is over too soon to learn anything from")


def fit(
    flights: Sequence[Flight],
    guess: Guess,
    which: Sequence[Number] = NUMBERS,
    say: Callable[[str], None] = print,
) -> Answer:
    for flight in flights:
        _tells_enough(flight)

    def score(points: Tensor) -> Tensor:
        copies = guess.moved(points)
        likely = sum(how_likely(flight, copies, len(points)) for flight in flights)
        return (likely / ALIKE - 0.5 * points.square().sum(-1)).nan_to_num(-1e9)

    fill = torch.eye(len(NUMBERS))[[NUMBERS.index(number) for number in which]]
    moved, unsure = best(lambda some: score(some @ fill), fill @ first_guess(flights, guess), say)
    everything = torch.ones(len(NUMBERS))  # what wasn't looked for is as unsure as it was
    everything[fill.argmax(-1)] = unsure
    return Answer(guess.moved(moved @ fill), moved @ fill, everything)


def delay(setup: Setup, flights: Sequence[Flight], say: Callable[[str], None] = print) -> Answer:
    """Only how late the drone obeys, for which a hover is enough. What else that takes along is
    left as unsure as it was."""
    loop_s = setup.source.late_s + setup.sticks_late_s
    which = [n for n in NUMBERS if n.name in FOR_DELAY]
    answer = fit(flights, Guess(setup.drone, setup.lens, loop_s), which, say)
    only = torch.where(torch.arange(len(NUMBERS)) == len(NUMBERS) - 1, answer.unsure, 1.0)
    return replace(answer, unsure=only)


def to_paste(answer: Answer, flights: Sequence[Flight], sure: float = 0.7) -> str:
    """Lines for the setup file, with only the numbers that the flights had something to say on."""
    lines = {"quad": [], "battery": [], "lens": []}
    parts = {"quad": answer.guess.drone.quad, "battery": answer.guess.drone.battery}
    parts["lens"] = answer.guess.lens
    top = []
    for number, unsure in zip(NUMBERS, answer.unsure.tolist(), strict=True):
        if unsure > sure:
            continue
        if number.part == "delay":
            ms = 1000 * number.off * unsure
            video = f"loop_s = {float(answer.guess.loop_s):.4f}  # to about {ms:.0f} ms"
            top = ["[video]", video, ""]
            continue
        off = number.off * unsure
        about = f"{100 * off:.0f} %" if number.share else f"{off:.1f}"
        for name in number.fields or (number.name,):
            value = float(getattr(parts[number.part], name))
            lines[number.part].append(f"{name} = {value:.4g}  # to about {about}")
    names = ", ".join(flight.path.name for flight in flights)
    drone = [*lines["quad"], *lines["battery"]]
    out = [f"# Found by air65 fit from {names}", *top]
    out += ["[drone]", *drone, ""] if drone else []
    out += ["[lens]", *lines["lens"]] if lines["lens"] else []
    return "\n".join(out).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logs", type=Path, nargs="+", help="flights to learn from")
    parser.add_argument("--setup", type=Path, required=True, help="the drone's setup file")
    parser.add_argument(
        "--delay", action="store_true", help="only how late it obeys, for which a hover is enough"
    )
    args = parser.parse_args()
    try:
        setup, flights = Setup.read(args.setup), [read(path) for path in args.logs]
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    if not setup.settings:
        sys.exit("Say in the setup file where the drone's settings are. See real.example.toml.")
    try:
        if args.delay:
            answer = delay(setup, flights)
        else:
            loop_s = setup.source.late_s + setup.sticks_late_s
            answer = fit(flights, Guess(setup.drone, setup.lens, loop_s))
    except ValueError as error:
        sys.exit(str(error))
    print("\nPut these into the setup file, over what it says now:\n")
    print(to_paste(answer, flights))


if __name__ == "__main__":
    main()
