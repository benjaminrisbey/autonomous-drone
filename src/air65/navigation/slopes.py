"""What the position filter keeps track of, and what errors in that do in the picture."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import pad

# The errors it keeps track of, by their place in the covariance: position (m, world), velocity
# (m/s, world), attitude (rad, body), rate (rad/s, body), log of the strength, stick delay (radio
# frames), and log of the drag. From SIZE on come those of its map: the gates it has found, or the
# points it was told of.
PLACE, SPEED, TILT, RATE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
STRENGTH, DELAY, DRAG, SIZE = 12, 13, 14, 15


def small(a: Tensor, b: Tensor) -> Tensor:
    """a @ b, where `b` has only a few rows, one of them after the other. A graphics card would need
    longer to start a million tiny products than to do them. This way torch.compile makes them a
    part of the sums around them."""
    out, *more = (x * y for x, y in zip(a.split(1, -1), b.split(1, -2), strict=True))
    for part in more:
        out = out + part
    return out


class Slopes(NamedTuple):
    """How far each of k points moves in the picture with each belief, (n, k, 2, size), without
    those that make no difference to it."""

    place: Tensor  # (n, k, 2, 3), with where the drone is
    tilt: Tensor  # (n, k, 2, 3), with how it is turned
    # And with the numbers that the map keeps for this point, or for the gate it is a corner of:
    # (n, k, 2, how many). Nothing if it keeps none.
    own: Tensor | None = None

    def times(self, x: Tensor) -> Tensor:
        """All the slopes, as a matrix (n, 2 k, size), times `x` (n, size, any)."""
        out = small(self.place.flatten(1, 2), x[:, PLACE])
        out = out + small(self.tilt.flatten(1, 2), x[:, TILT])
        if self.own is not None:
            on_map = x[:, SIZE:].unflatten(1, (-1, self.own.shape[-1]))
            points = self.own.shape[1] // on_map.shape[1]  # that each thing on the map has
            out = out + small(self.own, on_map.repeat_interleave(points, 1)).flatten(1, 2)
        return out

    def whole(self, size: int) -> Tensor:
        """All of them, (n, k, 2, size)."""
        return self.times(torch.eye(size).to(self.place)[None]).unflatten(1, (-1, 2))


class InPicture(NamedTuple):
    """How far off points are in the picture, by the errors of the beliefs."""

    slopes: Slopes
    felt: Tensor  # (n, 2 k, size), the slopes times the covariance of the beliefs
    shared: Tensor  # (n, 2 k, 2 k), and times the slopes again: that of the points' places

    @classmethod
    def by(cls, slopes: Slopes, cov: Tensor) -> "InPicture":
        felt = slopes.times(cov)
        return cls(slopes, felt, slopes.times(felt.mT))

    def doubting(self, doubts: Tensor) -> "InPicture":
        """The same once `doubts` (n, SIZE) are added to the variances of what it believes of the
        drone."""
        felt, shared = self.felt, self.shared
        for slopes, part in ((self.slopes.place, PLACE), (self.slopes.tilt, TILT)):
            rows = slopes.flatten(1, 2)
            more = rows * doubts[:, None, part]
            felt = felt + pad(more, (part.start, felt.shape[2] - part.stop))
            shared = shared + small(more, rows.mT)
        return InPicture(self.slopes, felt, shared)
