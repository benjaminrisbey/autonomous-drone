"""How a pilot is taught, in figures: how often it tries, and what is worth how much to it.

Nothing here needs torch, so that the site on the internet can tell of it on a small server.
"""

from dataclasses import dataclass

DRONES = 16384  # that learn at once, unless told otherwise
FRAMES = 32  # flown between updates
PASSES = 4  # over those frames, each update
BATCHES = 4  # in each pass
DISCOUNT, TRACE = 0.99, 0.95  # what a reward is worth a frame later, so it looks a second ahead
CLIP = 0.2
KL_TARGET = 0.02
ENTROPY = 0.01  # reward for trying things out; fades to nothing by the end, as does the step size
FADES_FROM = 0.5  # share of the training
FIRST_STEP, LEAST_STEP, MAX_STEP = 1e-3, 1e-5, 2e-3
SPREADS = (-2.3, 0.0)  # logarithms of the least and the most it may try things out
LAST_SPREAD = 1.0  # the most by the end, not as a logarithm: as much as at any other time
SHOW_EVERY_S = 10.0

# Rewards. Metres flown along the guide earn one each, so that whoever is quicker earns more.
GATE = 0.5
SPIN = -0.00002  # per (rad/s)^2, each frame: enough against needless spinning, little against flips
JERKY = -0.002  # per unit^2 the action changes, each frame
MOST_DOUBT_M = 0.5  # being unsure of its position costs no more than this much doubt does
TOO_FAST = -3.0  # a second, for each m/s above its pace. Each m/s quicker earns about 1.5
ENOUGH_AIR_M = 0.12  # a pipe that is further away than this costs nothing
# The longest a gate may take where missing one costs something: steady pilots take longer for fewer
# than one gate in a thousand. The sooner a flight ends after its mistake, the more it learns from
# it. With the usual discount a point counts a third as much a second earlier, and 5 % three seconds
# earlier.
MISSED_S = 1.0
LAST_CRASH = -5.0


@dataclass(frozen=True)
class Crashes:
    """The reward for a crash. If it costs a lot from the start, the policy learns to hover and
    never dares to move, so it grows between two shares of the training."""

    first: float = -1.0
    last: float = -10.0
    grows: tuple[float, float] = (0.3, 0.7)

    def at(self, spent: float) -> float:
        start, end = self.grows
        share = min(max((spent - start) / (end - start), 0.0), 1.0)
        return self.first + (self.last - self.first) * share

    def settled(self, spent: float) -> bool:
        """Whether a crash costs as much by then as it will at the end."""
        return self.first == self.last or spent >= self.grows[1]
