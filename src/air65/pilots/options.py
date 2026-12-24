"""The options with which a program is told what its drones are like, and what stands between them
and their pilot. Every program that flies simulated drones round pipes has them."""

import argparse
from dataclasses import replace
from pathlib import Path

from air65.hardware.settings import Settings, described
from air65.physics.params import AIR65, TUNES, Drone

from .real import EXACT, REAL, Conditions


def tuned(tune: str) -> Drone[float]:
    """An Air65 with these flight controller settings: of TUNES, or a file with a drone's own. A
    setup file for remote.py also has what else is known of it."""
    if tune in TUNES:
        return replace(AIR65, controller=TUNES[tune])
    if tune.endswith(".toml"):
        return described(Path(tune))
    return replace(AIR65, controller=Settings.load(Path(tune)).controller())


def _tune(told: str) -> str:
    """For argparse, so that a bad name or file is noticed before anything starts."""
    try:
        tuned(told)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{told} is no name or settings file: {error}") from error
    return told


def add_tune(parser: argparse.ArgumentParser, usual: str = "simulator") -> None:
    parser.add_argument(
        "--tune",
        type=_tune,
        default=usual,
        help=f"whose flight controller settings: {', '.join(TUNES)}, or a file with what a "
        "drone's `diff all` printed",
    )


def add_drone_options(parser: argparse.ArgumentParser) -> None:
    """What the drone is like, and what stands between it and the policy."""
    add_tune(parser)
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    for name, usual in (("--video", REAL.video_frames), ("--sticks", REAL.stick_frames)):
        parser.add_argument(
            name,
            type=int,
            nargs=2,
            default=usual,
            metavar=("LEAST", "MOST"),
            help="how late they may be, in frames of 10 ms",
        )
    parser.add_argument(
        "--measured-to",
        type=float,
        help="how far out the measured delay of each drone may be, in frames; else it is unknown",
    )
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument(
        "--camera-deg", type=float, default=REAL.camera_deg, help="how far up its camera looks"
    )
    parser.add_argument(
        "--camera-off",
        type=float,
        default=REAL.camera_off_deg,
        metavar="DEG",
        help="how far from that it may really look, without the pilot knowing",
    )
    parser.add_argument(
        "--joints-off",
        type=float,
        default=REAL.joint_off_m,
        metavar="METRES",
        help="typical error in where the plan has each pipe joint",
    )
    parser.add_argument(
        "--weak-motor",
        type=float,
        default=REAL.weak_motor,
        metavar="SHARE",
        help="one motor of each drone may lack up to this share of its thrust, such as 0.15",
    )
    parser.add_argument(
        "--freezes",
        type=float,
        default=REAL.freezes,
        metavar="A SECOND",
        help="how often the video stands still for a moment; only with --by-camera",
    )


def conditions_from(args: argparse.Namespace) -> Conditions:
    if args.exact:
        return EXACT
    return replace(
        REAL,
        video_frames=tuple(args.video),
        stick_frames=tuple(args.sticks),
        camera_deg=args.camera_deg,
        camera_off_deg=args.camera_off,
        measured_to=args.measured_to,
        joint_off_m=args.joints_off,
        weak_motor=args.weak_motor,
        freezes=args.freezes,
    )
