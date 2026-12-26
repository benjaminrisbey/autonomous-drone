"""Measures how well a detector does, for the stand-ins that make the same mistakes without drawing:

    air65 detector-figures policies/joints.pt

Run it after teaching a detector something new, and put what it prints at the top of eyes.py.
"""

import argparse
import math
from pathlib import Path

import torch
from torch import Tensor

from air65.navigation import eyes
from air65.navigation.eyes import DRAWN_BADNESS
from air65.trials.racers import UNSEEN
from air65.vision.detector import SURE, Detector, corners_in
from air65.vision.real_rooms import RealRooms

from .train_joints import JointPictures, paired

BATCHES, BATCH = 60, 64
NEAR_PX = 10.0  # an answer further from a joint than this belongs to nothing
MIDDLE_ERROR = 0.6745  # of a normal error with a spread of 1, half are smaller than this
WILD_TIMES = 5  # the stand-ins make some errors this many times as large
FAR_OUT = 3.0  # spreads: where the wild errors show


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
def joints_and_answers(detector: Detector, pictures: JointPictures) -> tuple[Tensor, float]:
    """A row for each joint that should be found: its size in pixels, whether it was found, and its
    error across and down. And how many answers in a picture belong to nothing. Only the pictures
    of racing drones count: the stand-in only ever flies on known circuits."""
    rows, spare, used = [], 0, pictures.racing
    detector.eval()
    for _ in range(BATCHES):
        x, c = pictures.next(DRAWN_BADNESS)
        found = corners_in(detector(x))
        sure = found.sure > SURE
        sure[used:] = False
        c.seen[used:] = False
        spots, there = c.spot.flatten(1, 2), c.seen.flatten(1)
        gap = (found.spot[:, :, None] - spots[:, None]).norm(dim=-1)
        gap = gap.masked_fill(~sure[..., None] | ~there[:, None], math.inf)
        which, off = paired(gap, NEAR_PX)
        got = off.isfinite()
        spare += int(sure.sum()) - int(got.sum())
        errors = found.spot.gather(1, which[..., None].expand(-1, -1, 2)) - spots
        row = torch.cat((c.size[..., None], got[..., None], errors), -1)
        rows.append(row[there])
    return torch.cat(rows), spare / (BATCHES * used)


def table(rows: Tensor, sizes: tuple[float, ...]) -> dict[str, list[float] | float]:
    """The figures at these sizes. Each is from the joints nearer to that size than to the next."""
    size, found = rows[:, 0], rows[:, 1] > 0
    logs = torch.tensor(sizes, device=rows.device).log()
    nearest = (size.clamp(min=1e-3).log()[:, None] - logs).abs().argmin(-1)
    out = {"FOUND": [], "OFF": []}
    in_spreads = []
    for i in range(len(sizes)):
        here = nearest == i
        errors = rows[here & found]
        off = spread(errors[:, 2:4])
        out["FOUND"].append(found[here].float().mean().item())
        out["OFF"].append(off)
        in_spreads.append(errors[:, 2:4].flatten() / off)
    return out | {"WILD": wild_share(torch.cat(in_spreads))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("detector", type=Path)
    parser.add_argument("--rooms", type=Path, help="in the real rooms of this file")
    args = parser.parse_args()
    rooms = RealRooms.load(args.rooms, "cuda") if args.rooms else None
    pictures = JointPictures(BATCH, UNSEEN, testing=True, rooms=rooms)
    rows, invented = joints_and_answers(Detector.load(args.detector).cuda(), pictures)
    print(f"{len(rows)} joints in {BATCHES * pictures.racing} pictures")
    print("SIZES", eyes.SIZES)
    for name, measured in (table(rows, eyes.SIZES) | {"INVENTED": invented}).items():
        values = measured if isinstance(measured, list) else [measured]
        print(name, *(f"{value:.3f}" for value in values), "  in use:", getattr(eyes, name))


if __name__ == "__main__":
    main()
