"""Made-up circuits of pipes, so that a policy can learn to race round one it has never seen.

Each is a ring or a figure of eight with four to eight gates, on the same grid as the real ones. The
gates are one pipe wide and stand on the floor or one pipe up. Now and then the way goes over the
top of a gate and through it again, or dives into a box from above and leaves by its side.

Hard ones are closer to what people race: up to nine places, and among them two gates on top of each
other or side by side, flown through there and back, and posts to pass close by.
"""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

from torch import Tensor

from .circuit import PIPE_M, Circuits, Layout, build, smooth_loop, together, world

CLEAR_M = 0.16  # between the guide and every pipe
MOST_TRIES = 1000

Place = tuple[float, float, float]
Line = Callable[[float], tuple[float, float, tuple[float, float]]]  # angle to x, y and way ahead


class Part(NamedTuple):
    """What stands in one place."""

    gates: list[dict[str, Any]]  # as a Layout has them
    guide: list[Place]
    pipes: set[tuple[Place, Place]]
    spots: list[Place]  # to keep the other places away from


@dataclass(frozen=True)
class Kind:
    """What the circuits are like."""

    fewest: int = 4  # places with a gate
    most: int = 8
    high: float = 0.3  # share of gates that stand one pipe up
    eights: float = 0.4  # share of circuits that cross over themselves
    loops: float = 0.35  # share with a loop over a gate
    dives: float = 0.45  # and with a box to dive into
    ladders: float = 0.0  # and with two gates on top of each other
    slaloms: float = 0.0  # and with two side by side
    posts: float = 0.0  # and with a post to pass close by
    apart: float = 1.3  # between the middles of two gates, in pipes
    small: float = 1.0  # the least size, for a ring or a figure of eight


PLAIN = Kind()
HARD = Kind(
    fewest=6,
    most=9,
    high=0.4,
    loops=0.6,
    dives=0.6,
    ladders=0.7,
    slaloms=0.6,
    posts=0.7,
    apart=1.0,
    small=0.75,
)


def random_circuits(count: int, seed: int, kind: Kind = PLAIN) -> Circuits:
    return together(random_built(count, seed, kind))


def random_built(count: int, seed: int, kind: Kind = PLAIN) -> list[dict[str, Tensor]]:
    """To put together with others."""
    chance = random.Random(seed)
    return [_one(chance, kind) for _ in range(count)]


def _one(chance: random.Random, kind: Kind) -> dict[str, Tensor]:
    for _ in range(MOST_TRIES):
        layout = _layout(chance, kind)
        if layout and _is_clear(layout):
            return build("a random circuit", layout)
    raise RuntimeError("no random circuit worked out")


def _layout(chance: random.Random, kind: Kind) -> Layout | None:
    """A made-up circuit, or None if two of its gates would be too near each other."""
    count = chance.randint(kind.fewest, kind.most)
    line = _figure_of_eight(chance) if chance.random() < kind.eights else _ring(chance)
    if kind.small < 1:
        line = _shrunk(line, chance.uniform(kind.small, 1.0))
    first = chance.uniform(0, 2 * math.pi)
    looped, dived = chance.sample(range(count), 2)
    looped = looped if chance.random() < kind.loops else None
    dived = dived if chance.random() < kind.dives else None
    special = _specials(chance, [i for i in range(count) if i not in (looped, dived)], kind)
    gates, guide, spots = [], [], []
    pipes: set[tuple[Place, Place]] = set()
    for i in range(count):
        x, y, ahead = line(first + 2 * math.pi * (i + chance.uniform(-0.25, 0.25)) / count)
        faces = "x" if abs(ahead[0]) > abs(ahead[1]) else "y"
        way = (math.copysign(1, ahead[0]), 0) if faces == "x" else (0, math.copysign(1, ahead[1]))
        if i == dived:
            new = _dive(math.floor(x) + 0.5, math.floor(y) + 0.5, faces, way)
        else:
            up = 0 if i == looped else int(chance.random() < kind.high)
            x, y = (
                (round(x), math.floor(y) + 0.5) if faces == "x" else (math.floor(x) + 0.5, round(y))
            )
            if i in special:
                new = special[i]((x, y, up + 0.5), faces, way, chance)
            else:
                new = _upright((x, y, up + 0.5), faces, way, i == looped)
        if any(math.dist(a[:2], b[:2]) < kind.apart for a in new.spots for b in spots):
            return None
        spots += new.spots
        gates += new.gates
        guide += new.guide
        pipes |= new.pipes
    ends = sorted({end for pipe in pipes for end in pipe})
    return {"pipes": sorted(pipes), "joints": ends, "gates": gates, "guide": guide}


def _specials(chance: random.Random, free: list[int], kind: Kind) -> dict[int, Callable[..., Part]]:
    """Which of the free places get something other than a gate."""
    shapes = ((_ladder, kind.ladders), (_slalom, kind.slaloms), (_post, kind.posts))
    wanted = [shape for shape, share in shapes if share and chance.random() < share]
    return dict(zip(chance.sample(free, len(wanted)), wanted, strict=True)) if wanted else {}


def _ring(chance: random.Random) -> Line:
    wide, deep = chance.uniform(1.3, 3.0), chance.uniform(1.1, 2.2)
    way_round = chance.choice((-1, 1))

    def line(angle: float) -> tuple[float, float, tuple[float, float]]:
        c, s = math.cos(way_round * angle), math.sin(way_round * angle)
        return wide * c, deep * s, (-way_round * wide * s, way_round * deep * c)

    return line


def _figure_of_eight(chance: random.Random) -> Line:
    wide, deep = chance.uniform(2.0, 3.2), chance.uniform(1.1, 1.8)
    way_round = chance.choice((-1, 1))

    def line(angle: float) -> tuple[float, float, tuple[float, float]]:
        a = way_round * angle
        ahead = way_round * wide * math.cos(a), way_round * 2 * deep * math.cos(2 * a)
        return wide * math.sin(a), deep * math.sin(2 * a), ahead

    return line


def _shrunk(line: Line, size: float) -> Line:
    def smaller(angle: float) -> tuple[float, float, tuple[float, float]]:
        x, y, ahead = line(angle)
        return size * x, size * y, ahead

    return smaller


def _upright(middle: Place, faces: str, way: tuple[float, float], looped: bool) -> Part:
    x, y, z = middle
    gate = {"middle": middle, "faces": faces, "size": [1, 1]}

    def beside(off: float, up: float) -> Place:
        return x + off * way[0], y + off * way[1], up

    through = [beside(off, z) for off in (-0.45, 0, 0.45)]
    if not looped:
        return Part([gate], through, _frame(middle, faces), [middle])
    over = [beside(0.75, 1.15), beside(0, 1.75), beside(-0.75, 1.15)]
    return Part([gate, gate], [*through, *over, *through], _frame(middle, faces), [middle])


def _ladder(middle: Place, faces: str, way: tuple[float, float], chance: random.Random) -> Part:
    """Two gates on top of each other: ahead through the lower one, back through the upper one and
    ahead over the top, or the same downwards."""
    x, y, _ = middle
    low, high = (x, y, 0.5), (x, y, 1.5)
    gates = [{"middle": at, "faces": faces, "size": [1, 1]} for at in (low, high)]
    climb = [(-0.45, 0.5), (0, 0.5), (0.45, 0.5), (0.95, 1.0), (0.45, 1.5), (0, 1.5), (-0.45, 1.5)]
    climb += [(-0.95, 2.0), (-0.45, 2.5), (0, 2.6), (0.6, 2.3)]
    if chance.random() < 0.5:
        gates.reverse()
        climb = [(-off, up) for off, up in reversed(climb)]
    guide = [(x + off * way[0], y + off * way[1], up) for off, up in climb]
    return Part(gates, guide, _frame(high, faces), [low])


def _slalom(middle: Place, faces: str, way: tuple[float, float], chance: random.Random) -> Part:
    """Two gates side by side: ahead through one, back through the other, and ahead past its far
    post."""
    x, y, z = middle
    side = chance.choice((-1, 1))
    across = (abs(way[1]) * side, abs(way[0]) * side)

    def at(off: float, beside: float) -> Place:
        return x + off * way[0] + beside * across[0], y + off * way[1] + beside * across[1], z

    path = [(-0.45, 0), (0, 0), (0.45, 0), (0.95, 0.5), (0.45, 1), (0, 1), (-0.45, 1)]
    path += [(-0.95, 1.5), (-0.45, 2), (0, 2), (0.45, 2)]
    spots = [at(0, 0), at(0, 1)]
    gates = [{"middle": spot, "faces": faces, "size": [1, 1]} for spot in spots]
    pipes = _frame(spots[0], faces) | _frame(spots[1], faces)
    return Part(gates, [at(*place) for place in path], pipes, [*spots, at(0, 2)])


def _post(middle: Place, faces: str, way: tuple[float, float], chance: random.Random) -> Part:
    """A post two pipes high, to be passed on one side, no further away than a pipe."""
    x, y, z = middle
    side = chance.choice((-0.5, 0.5))
    foot = (x + side * abs(way[1]), y + side * abs(way[0]))
    pipes: set[tuple[Place, Place]] = {((*foot, k), (*foot, k + 1)) for k in (0, 1)}
    gate = {"middle": (x, y, 1), "faces": faces, "size": [1, 2]}
    guide = [(x + off * way[0], y + off * way[1], z) for off in (-0.45, 0, 0.45)]
    return Part([gate], guide, pipes, [middle])


def _dive(x: float, y: float, faces: str, way: tuple[float, float]) -> Part:
    """A box one pipe wide and high: in through the top, and out through the side ahead."""
    side = (x + 0.5 * way[0], y + 0.5 * way[1], 0.5)
    gates = [
        {"middle": (x, y, 1.0), "faces": "z", "size": [1, 1]},
        {"middle": side, "faces": faces, "size": [1, 1]},
    ]
    guide = [(x - 0.45 * way[0], y - 0.45 * way[1], 1.7), (x, y, 1.45), (x, y, 1.0)]
    guide += [(x + 0.1 * way[0], y + 0.1 * way[1], 0.6), side]
    guide += [(x + way[0], y + way[1], 0.5)]
    back = (x - 0.5 * way[0], y - 0.5 * way[1], 0.5)
    pipes = _frame(side, faces) | _frame(back, faces)
    across = "y" if faces == "x" else "x"
    for s in (-0.5, 0.5):
        pipes |= _frame((x + s * abs(way[1]), y + s * abs(way[0]), 0.5), across)
    return Part(gates, guide, pipes, [(x, y, 1.0)])


def _frame(middle: Place, faces: str) -> set[tuple[Place, Place]]:
    """The pipes round a gate, and those that hold it up. It has none along the floor."""
    x, y, z = middle
    side = (0, 0.5) if faces == "x" else (0.5, 0)
    left, right = ((x + s * side[0], y + s * side[1]) for s in (-1, 1))
    top = round(z + 0.5)
    uprights = {((*post, k), (*post, k + 1)) for post in (left, right) for k in range(top)}
    return uprights | {((*left, k), (*right, k)) for k in range(1, top + 1)}


def _is_clear(layout: Layout) -> bool:
    """Whether the guide keeps away from the pipes and the floor."""
    line = smooth_loop(world(layout["guide"]), 24)
    start, end = world(layout["pipes"]).unbind(1)
    along = end - start
    off = line[:, None] - start
    share = ((off * along).sum(-1) / PIPE_M**2).clamp(0, 1)
    gap = (off - share[..., None] * along).norm(dim=-1).min()
    return bool(gap > CLEAR_M and line[:, 2].max() < -0.12)
