"""Made-up circuits of pipes, so that a policy can learn to race round one it has never seen.

Each is a ring or a figure of eight with four to eight gates, on the same grid as the real ones. The
gates are one pipe wide and stand on the floor or one pipe up. Now and then the way goes over the top
of a gate and through it again, or dives into a box from above and leaves by its side.
"""

import math
import random
from collections.abc import Callable

from torch import Tensor

from .circuit import PIPE_M, Circuits, build, smooth_loop, together, world

FEWEST, MOST = 4, 8  # places with a gate
HIGH = 0.3  # share of gates that stand one pipe up
EIGHTS = 0.4  # share of circuits that cross over themselves
LOOPS = 0.35  # share with a loop over a gate
DIVES = 0.45  # and with a box to dive into
CLEAR_M = 0.16  # between the guide and every pipe
APART = 1.3  # between the middles of two gates, in pipes
MOST_TRIES = 1000

Place = tuple[float, float, float]
Line = Callable[[float], tuple[float, float, tuple[float, float]]]  # angle to x, y and way ahead
Part = tuple[list[dict], list[Place], set[tuple[Place, Place]]]  # gates, guide and pipes


def random_circuits(count: int, seed: int) -> Circuits:
    return together(random_built(count, seed))


def random_built(count: int, seed: int) -> list[dict[str, Tensor]]:
    """To put together with others."""
    chance = random.Random(seed)
    return [_one(chance) for _ in range(count)]


def _one(chance: random.Random) -> dict[str, Tensor]:
    for _ in range(MOST_TRIES):
        layout = _layout(chance)
        if layout and _is_clear(layout):
            return build("a random circuit", layout)
    raise RuntimeError("no random circuit worked out")


def _layout(chance: random.Random) -> dict | None:
    """In the form of circuits.json, or None if two gates would be too near each other."""
    count = chance.randint(FEWEST, MOST)
    line = _figure_of_eight(chance) if chance.random() < EIGHTS else _ring(chance)
    first = chance.uniform(0, 2 * math.pi)
    looped, dived = chance.sample(range(count), 2)
    looped = looped if chance.random() < LOOPS else None
    dived = dived if chance.random() < DIVES else None
    gates, guide, middles = [], [], []
    pipes: set[tuple[Place, Place]] = set()
    for i in range(count):
        x, y, ahead = line(first + 2 * math.pi * (i + chance.uniform(-0.25, 0.25)) / count)
        faces = "x" if abs(ahead[0]) > abs(ahead[1]) else "y"
        way = (math.copysign(1, ahead[0]), 0) if faces == "x" else (0, math.copysign(1, ahead[1]))
        if i == dived:
            new = _dive(math.floor(x) + 0.5, math.floor(y) + 0.5, faces, way)
        else:
            up = 0 if i == looped else int(chance.random() < HIGH)
            x, y = (
                (round(x), math.floor(y) + 0.5) if faces == "x" else (math.floor(x) + 0.5, round(y))
            )
            new = _upright((x, y, up + 0.5), faces, way, i == looped)
        middle = new[0][0]["middle"]
        if any(math.dist(middle[:2], other[:2]) < APART for other in middles):
            return None
        middles.append(middle)
        gates += new[0]
        guide += new[1]
        pipes |= new[2]
    ends = sorted({end for pipe in pipes for end in pipe})
    return {"pipes": sorted(pipes), "joints": ends, "gates": gates, "guide": guide}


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


def _upright(middle: Place, faces: str, way: tuple[float, float], looped: bool) -> Part:
    x, y, z = middle
    gate = {"middle": middle, "faces": faces, "size": [1, 1]}

    def beside(off: float, up: float) -> Place:
        return x + off * way[0], y + off * way[1], up

    through = [beside(off, z) for off in (-0.45, 0, 0.45)]
    if not looped:
        return [gate], through, _frame(middle, faces)
    over = [beside(0.75, 1.15), beside(0, 1.75), beside(-0.75, 1.15)]
    return [gate, gate], [*through, *over, *through], _frame(middle, faces)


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
    return gates, guide, pipes


def _frame(middle: Place, faces: str) -> set[tuple[Place, Place]]:
    """The pipes round a gate, and those that hold it up. It has none along the floor."""
    x, y, z = middle
    side = (0, 0.5) if faces == "x" else (0.5, 0)
    left, right = ((x + s * side[0], y + s * side[1]) for s in (-1, 1))
    top = round(z + 0.5)
    uprights = {((*post, k), (*post, k + 1)) for post in (left, right) for k in range(top)}
    return uprights | {((*left, k), (*right, k)) for k in range(1, top + 1)}


def _is_clear(layout: dict) -> bool:
    """Whether the guide keeps away from the pipes and the floor."""
    line = smooth_loop(world(layout["guide"]), 24)
    start, end = world(layout["pipes"]).unbind(1)
    along = end - start
    off = line[:, None] - start
    share = ((off * along).sum(-1) / PIPE_M**2).clamp(0, 1)
    gap = (off - share[..., None] * along).norm(dim=-1).min()
    return bool(gap > CLEAR_M and line[:, 2].max() < -0.12)
