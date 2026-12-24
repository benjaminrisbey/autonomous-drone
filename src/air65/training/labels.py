"""Real pictures with their corners or joints, for teaching and testing a detector."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from torch import Tensor

from air65.vision.camera import WIDTH
from air65.vision.render import Corners

from .saving import write_whole

TESTED = 0.2  # the last share of every video is never learned from


@dataclass(frozen=True)
class Labels:
    """Pictures (n, 3, HEIGHT, WIDTH) as bytes, in the order they came, and what is in them."""

    pictures: Tensor
    corners: Corners
    numbers: Tensor  # (n,), what the page to check them calls them

    def __len__(self) -> int:
        return len(self.pictures)

    def __getitem__(self, some: Tensor | slice) -> "Labels":
        return Labels(self.pictures[some], picked(self.corners, some), self.numbers[some])

    def without(self, numbers: list[int]) -> "Labels":
        unknown = set(numbers) - set(self.numbers.tolist())
        if unknown:
            raise ValueError(f"there are no pictures {sorted(unknown)}")
        return self[~torch.isin(self.numbers, torch.tensor(numbers, dtype=torch.long))]

    def save(self, path: Path) -> None:
        corners = {f.name: getattr(self.corners, f.name) for f in fields(Corners)}
        write_whole({"pictures": self.pictures, "numbers": self.numbers, "corners": corners}, path)

    @classmethod
    def load(cls, path: Path) -> "Labels":
        told = torch.load(path, map_location="cpu", weights_only=True)
        return cls(told["pictures"], Corners(**told["corners"]), told["numbers"])


def picked(corners: Corners, some: Tensor | slice) -> Corners:
    return Corners(*(getattr(corners, f.name)[some] for f in fields(Corners)))


def together(all_corners: list[Corners]) -> Corners:
    """Of several lots of pictures. Those with fewer gates or joints get some that aren't seen."""
    most = max(c.seen.shape[1] for c in all_corners)

    def padded(x: Tensor) -> Tensor:
        return torch.cat((x, x.new_zeros(len(x), most - x.shape[1], *x.shape[2:])), 1)

    names = [f.name for f in fields(Corners)]
    return Corners(*(torch.cat([padded(getattr(c, n)) for c in all_corners]) for n in names))


class RealPictures:
    """Gives them out at random. `testing` gives only those that are never learned from."""

    def __init__(
        self, paths: Sequence[Path], b: int, seed: int, device: str, testing: bool = False
    ) -> None:
        self.b, self.testing, self.device = b, testing, device
        self.random = torch.Generator(device=device).manual_seed(seed)
        parts = []
        for path in paths:
            labels = Labels.load(path)
            learned = round(len(labels) * (1 - TESTED))
            parts.append(labels[learned:] if testing else labels[:learned])
        if len({p.corners.seen.shape[2] for p in parts}) > 1:
            raise ValueError("some of these videos show gates and some show pipes")
        self.each = parts[0].corners.seen.shape[2]  # 4 corners to a gate, or 1 joint
        self.pictures = torch.cat([p.pictures for p in parts])
        self.corners = together([p.corners for p in parts])
        if not len(self.pictures):
            raise ValueError("there are no pictures in these files")

    def next(self, _badness: float | None = None) -> tuple[Tensor, Corners]:
        """They have a real radio link's faults already. To learn from, they are also shown the
        other way round, lighter or darker, and with more noise."""
        random, device = self.random, self.device
        some = torch.randint(len(self.pictures), (self.b,), generator=random, device=device).cpu()
        x = self.pictures[some].to(device).float() / 255
        corners = picked(self.corners, some)
        corners = Corners(*(getattr(corners, f.name).to(device) for f in fields(Corners)))
        if self.testing:
            return x, corners
        flip = torch.rand(self.b, generator=random, device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)

        def turned(spots: Tensor) -> Tensor:
            there = torch.stack((WIDTH - spots[..., 0], spots[..., 1]), -1)
            return torch.where(flip.view(-1, *[1] * (spots.dim() - 1)), there, spots)

        corners = replace(corners, spot=turned(corners.spot), middle=turned(corners.middle))
        gain, more, noise = torch.rand(3, self.b, 1, 1, 1, generator=random, device=device)
        x = x * (0.75 + 0.5 * gain) + 0.1 * (more - 0.5)
        grain = torch.randn(x.shape, generator=random, device=device)
        return (x + 0.04 * noise * grain).clamp(0, 1), corners
