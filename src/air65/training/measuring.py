"""Measures where a track's pipe joints really stand, from a video of the drone going round it:

    air65 measuring logs/2026-..._by-hand.jsonl --setup my-drone.toml --circuit track1

Nobody builds a track to the centimetre, and a pilot that takes the joints for 3 cm from where they
are often crashes. So before the first flight, take the propellers off, put the drone on the floor,
and record with `air65 footage` while someone carries it once round the track. Walk slowly, a metre
or so outside the pipes, with the camera towards them. A slow flight does as well.

Where the camera was in each picture and where the joints are is worked out together (tracing.py),
beginning with the plan. Pictures don't tell how large everything is, where it is in the room or
which way it is turned. All that stays as the plan has it, so the pipes have to be cut to length.

It writes the places to a file. The setup file names it, and then pilots go by it:

    [pipes]
    measured = "track1.joints.toml"
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from air65.hardware.pipes import Measured
from air65.hardware.setup import WORST_JOINT_M, Setup
from air65.navigation.eyes import READOUT_S
from air65.navigation.joint_sight import DETECTOR
from air65.records.flightlog import read
from air65.tracks.circuit import load
from air65.tracks.layouts import names
from air65.vision.camera import Lens
from air65.vision.detector import Detector, Found

from .marking import seen_in
from .tracing import Scenery, Tracer, fitted

OFF_M = 0.03  # how far joints typically are from the plan, unless the setup file says
LEAST_M = 0.003  # no camera is quite like the lens we take it for, so never claim to know better
WELL_M = 0.01  # a joint not known this well has to be looked at again
ENOUGH = 0.5  # of the pictures: one lap with 29 % had a joint 14 cm wrong without knowing it
ROUNDS = 2  # with the joints in better places it knows better where the camera was


@dataclass(frozen=True)
class Measuring:
    joints: Tensor  # (j, 3)
    sure_m: Tensor  # (j,), typical error of each place, in each direction
    lens: Lens
    known: int  # pictures in which it is clear where the camera was


def without_the_whole(cov: Tensor, points: Tensor) -> Tensor:
    """The same errors (3k, 3k), but for what moves or turns all points together."""
    away = (points - points.mean(0)).double()
    axes = torch.eye(3).double()
    shifts = axes.repeat(len(points), 1)
    turns = torch.stack([torch.linalg.cross(axis.expand_as(away), away) for axis in axes], -1)
    whole, _ = torch.linalg.qr(torch.cat((shifts, turns.flatten(0, 1)), -1))
    kept = torch.eye(len(whole)).double() - whole @ whole.T
    return kept @ cov @ kept


@torch.no_grad()
def measured(
    times: Tensor, found: Found, plan: Tracer, off_m: float, stands: Tensor | None = None
) -> Measuring:
    """Where the joints are, from what the detector found in each picture. `plan` has them within
    typically `off_m` of there."""
    tracer, cov, known = plan, None, 0
    for _ in range(ROUNDS):
        traces = tracer.trace(times, found, stands)
        if not traces:
            raise ValueError(
                "it is nowhere clear where the camera was. Does the plan fit what stands there, "
                "and does the detector find anything? `air65 remote --video-only` tells."
            )
        known = sum(len(trace.pictures) for trace in traces)
        if known < ENOUGH * len(times):
            raise ValueError(
                f"it is clear where the camera was in only {known} of {len(times)} pictures, and "
                "from so few the joints can come out quite wrong. Carry it round again, more "
                "slowly and a little further from the pipes, with as many in view as you can."
            )
        tracer, cov = fitted(tracer, found, traces, plan, off_m)
    joints = tracer.scenery.points
    sure = without_the_whole(cov, joints).diagonal().view(-1, 3).mean(-1).sqrt().float()
    return Measuring(joints, sure.clamp(min=LEAST_M), tracer.lens, known)


def told(measuring: Measuring, plan: Tensor, pictures: int) -> str:
    """What came out, in words."""
    moved = (measuring.joints - plan).norm(dim=-1)
    typical, most = (100 * x.item() for x in (moved.median(), moved.max()))
    lines = [
        f"It is clear where the camera was in {measuring.known} of {pictures} pictures.",
        f"The joints are typically {typical:.1f} cm from the plan, and at most {most:.1f} cm.",
    ]
    unsure = (measuring.sure_m > WELL_M).nonzero()[:, 0].tolist()
    for j in unsure:
        north, east, down = plan[j].tolist()
        lines.append(
            f"The joint {north:.2f} m north, {east:.2f} m east and {-down:.2f} m up is only "
            f"known to {100 * measuring.sure_m[j]:.1f} cm: go round again and look at it longer."
        )
    if moved.max() > WORST_JOINT_M:
        lines.append("That is far. Is a pipe missing, or does something else stand there?")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log", type=Path, help="a log with video, beginning on the floor")
    parser.add_argument("--setup", type=Path, required=True, help="the drone's setup file")
    parser.add_argument("--circuit", choices=names(), required=True, help="what stands there")
    parser.add_argument("--out", type=Path, help="else CIRCUIT.joints.toml beside the setup file")
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = args.out or args.setup.with_name(f"{args.circuit}.joints.toml")
    try:
        setup = Setup.read(args.setup)
        times, found = seen_in(read(args.log), Detector.load(args.detector), args.device)
        plan = Tracer(Scenery.of(load([args.circuit])), setup.lens, READOUT_S)
        stands = torch.tensor(setup.place) if setup.place else None
        measuring = measured(times, found, plan, setup.joint_off_m or OFF_M, stands)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(told(measuring, plan.scenery.points, len(times)))
    off_m = measuring.sure_m.square().mean().sqrt().item()
    Measured(args.circuit, measuring.joints, off_m).save(out)
    print(f'The places are in {out}. In the setup file:\n[pipes]\nmeasured = "{out.name}"')


if __name__ == "__main__":
    main()
