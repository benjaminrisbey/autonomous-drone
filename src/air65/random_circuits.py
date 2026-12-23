"""Made-up circuits of pipes, so that a policy can learn to race round one it has never seen.

Each is a loop of four to seven gates on the same grid as the real ones, one pipe wide and one or
two pipes up, and sometimes it goes over the top of a gate and through it again.
"""

import math
import random

from torch import Tensor

from .circuit import PIPE_M, Circuits, build, smooth_loop, together, world

FEWEST, MOST = 4, 7  # gates, not counting a second time through one
HIGH = 0.3  # share of gates that stand one pipe up
LOOPS = 0.3  # share of circuits with a loop over a gate
CLEAR_M = 0.16  # between the guide and every pipe
APART = 1.3  # between the middles of two gates, in pipes
MOST_TRIES = 1000

Place = tuple[float, float, float]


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
    wide, deep = chance.uniform(1.3, 2.6), chance.uniform(1.1, 2.0)
    way_round, first = chance.choice((-1, 1)), chance.uniform(0, 2 * math.pi)
    loop = chance.randrange(count) if chance.random() < LOOPS else None
    gates, guide, middles = [], [], []
    pipes: set[tuple[Place, Place]] = set()
    for i in range(count):
        angle = first + way_round * 2 * math.pi * (i + chance.uniform(-0.25, 0.25)) / count
        x, y = wide * math.cos(angle), deep * math.sin(angle)
        ahead = (-way_round * wide * math.sin(angle), way_round * deep * math.cos(angle))
        up = 0 if i == loop else int(chance.random() < HIGH)
        if abs(ahead[0]) > abs(ahead[1]):
            faces, way = "x", (math.copysign(1, ahead[0]), 0)
            x, y = round(x), math.floor(y) + 0.5
        else:
            faces, way = "y", (0, math.copysign(1, ahead[1]))
            x, y = math.floor(x) + 0.5, round(y)
        middle = (x, y, up + 0.5)
        if any(math.dist(middle, other) < APART for other in middles):
            return None
        middles.append(middle)
        gate = {"middle": middle, "faces": faces, "size": [1, 1]}
        pipes |= _frame(middle, faces)

        def beside(off: float, z: float, x=x, y=y, way=way) -> Place:
            return x + off * way[0], y + off * way[1], z

        through = [beside(off, middle[2]) for off in (-0.45, 0, 0.45)]
        gates.append(gate)
        guide += through
        if i == loop:
            gates.append(gate)
            guide += [beside(0.75, 1.15), beside(0, 1.75), beside(-0.75, 1.15), *through]
    ends = sorted({end for pipe in pipes for end in pipe})
    return {"pipes": sorted(pipes), "joints": ends, "gates": gates, "guide": guide}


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
