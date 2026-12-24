"""Measures how well a detector does, for the stand-ins that make the same mistakes without drawing:

    air65 detector-figures policies/detector.pt            for eyes.py
    air65 detector-figures policies/joints.pt --joints     for joint_sight.py

Run it after teaching a detector something new, and put what it prints at the top of that file.
"""

import argparse
import math
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.navigation import eyes, joint_sight
from air65.navigation.eyes import DRAWN_BADNESS, with_orange_gates
from air65.trials.evaluate import UNSEEN
from air65.vision.detector import SURE, Detector, corners_in
from air65.vision.real_rooms import RealRooms
from air65.vision.render import Scene

from .train_detector import AnyPictures, GatePictures, paired
from .train_joints import JointPictures

BATCHES, BATCH = 60, 64
NEAR_PX = 10.0  # an answer further from a corner than this belongs to nothing
MIDDLE_ERROR = 0.6745  # of a normal error with a spread of 1, half are smaller than this
WILD_TIMES = 5  # the stand-ins make some errors this many times as large
FAR_OUT = 3.0  # spreads: where the wild errors show


class OrangePictures(GatePictures):
    @override
    def _scenes(self, b: int) -> Scene:
        return with_orange_gates(super()._scenes(b))


def spread(errors: Tensor) -> float:
    """The spread of normal errors that are like these. A few wild ones hardly change it."""
    return errors.abs().median().item() / MIDDLE_ERROR if len(errors) else math.nan


def wild_share(errors: Tensor) -> float:
    """How many errors must be WILD_TIMES as large, given errors in spreads, for as many to be
    FAR_OUT."""

    def beyond(spreads: float) -> float:
        return math.erfc(spreads / math.sqrt(2))

    usual, wild = beyond(FAR_OUT), beyond(FAR_OUT / WILD_TIMES)
    share = (errors.abs() > FAR_OUT).float().mean().item()
    return max(share - usual, 0.0) / (wild - usual)


@torch.no_grad()
def corners_and_answers(
    detector: Detector, pictures: AnyPictures, used: int
) -> tuple[Tensor, float]:
    """A row for each corner that should be found: the size of its gate in pixels, whether it was
    found, its error across and down, and that of the way to the middle. And how many answers in a
    picture belong to nothing. Only the first `used` pictures of each batch count."""
    rows, spare = [], 0
    detector.eval()
    for _ in range(BATCHES):
        x, c = pictures.next(DRAWN_BADNESS)
        found = corners_in(detector(x))
        sure = found.sure > SURE
        sure[used:] = False
        c.seen[used:] = False
        spots, there, each = c.spot.flatten(1, 2), c.seen.flatten(1), c.seen.shape[-1]
        gap = (found.spot[:, :, None] - spots[:, None]).norm(dim=-1)
        gap = gap.masked_fill(~sure[..., None] | ~there[:, None], math.inf)
        which, off = paired(gap, NEAR_PX)
        got = off.isfinite()
        spare += int(sure.sum()) - int(got.sum())

        def picked(answers: Tensor, which: Tensor = which) -> Tensor:
            return answers.gather(1, which[..., None].expand(-1, -1, 2))

        size = c.size.repeat_interleave(each, -1)
        middle = c.middle.repeat_interleave(each, 1)
        errors = picked(found.spot) - spots, picked(found.middle) - middle
        row = torch.cat((size[..., None], got[..., None], *errors), -1)
        rows.append(row[there])
    return torch.cat(rows), spare / (BATCHES * used)


def table(rows: Tensor, sizes: tuple[float, ...]) -> dict[str, list[float] | float]:
    """The figures at these sizes. Each is from the corners nearer to that size than to the next."""
    size, found = rows[:, 0], rows[:, 1] > 0
    logs = torch.tensor(sizes, device=rows.device).log()
    nearest = (size.clamp(min=1e-3).log()[:, None] - logs).abs().argmin(-1)
    out = {"FOUND": [], "OFF": [], "OFF_MIDDLE": []}
    in_spreads = []
    for i in range(len(sizes)):
        here = nearest == i
        errors = rows[here & found]
        off = spread(errors[:, 2:4])
        out["FOUND"].append(found[here].float().mean().item())
        out["OFF"].append(off)
        out["OFF_MIDDLE"].append(spread(errors[:, 4:6]))
        in_spreads.append(errors[:, 2:4].flatten() / off)
    return out | {"WILD": wild_share(torch.cat(in_spreads))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("detector", type=Path)
    parser.add_argument("--joints", action="store_true", help="it finds the joints of pipes")
    parser.add_argument("--rooms", type=Path, help="in the real rooms of this file, for joints")
    args = parser.parse_args()
    kind, now = (JointPictures, joint_sight) if args.joints else (OrangePictures, eyes)
    rooms = RealRooms.load(args.rooms, "cuda") if args.rooms else None
    pictures = kind(BATCH, UNSEEN, testing=True, rooms=rooms)
    # The stand-in for the joints only ever flies on known circuits, like the first of its pictures.
    used = pictures.racing if isinstance(pictures, JointPictures) else BATCH
    rows, invented = corners_and_answers(Detector.load(args.detector).cuda(), pictures, used)
    print(f"{len(rows)} corners in {BATCHES * used} pictures")
    print("SIZES", now.SIZES)
    for name, measured in (table(rows, now.SIZES) | {"INVENTED": invented}).items():
        if hasattr(now, name):  # joints have no way to a middle
            values = measured if isinstance(measured, list) else [measured]
            print(name, *(f"{value:.3f}" for value in values), "  in use:", getattr(now, name))


if __name__ == "__main__":
    main()
