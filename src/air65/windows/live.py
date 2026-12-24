"""Watch thousands of drones race, live, in a window drawn with Raylib.

    uv run --group live air65 live

The keys 1 to 4 choose the track: two real race tracks built from pipes, made-up ones, or gates. The
real tracks are flown by the newest pilot that was trained, if runs/latest/ has one. On the gates it
flies copies of one policy that were kept while it was learning, from the first try to the finished
one.

The drones really fly while you watch. The last half minute is kept, so it can be wound back, and
any crash in it replayed. Around the picture stands what has happened on this track since then: who
gets round, how fast, and which gates cost crashes and time.

It has two looks, and O changes between them: a thermal camera's picture, and streaks of light. It
opens with the one that was used last.
"""

import argparse
from pathlib import Path

import pyray as rl
import torch

from air65.paths import SAVED
from air65.training.history import History
from air65.trials.pipe_pilots import NEWEST

from .grounds import CHOICES, Grounds
from .thermal_show import ThermalShow
from .window import open_window

LEARNING = SAVED / "learning.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", choices=CHOICES, default="track1", help="where to start")
    parser.add_argument("--drones", type=int, default=4000)
    parser.add_argument("--history", type=Path, default=LEARNING, help="from train --keep-history")
    parser.add_argument(
        "--trained", action="store_true", help="gates: start with the finished policy"
    )
    parser.add_argument(
        "--newest",
        type=Path,
        default=NEWEST,
        metavar="FOLDER",
        help="where the pilot for tracks 1 and 2 is, if not the one in policies/",
    )
    parser.add_argument("--seed", type=int, default=0, help="which tracks and drones")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    history = History.load(args.history)
    open_window("Drones racing")
    last = len(history.copies) - 1
    grounds, stage = Grounds(args.drones, args.seed, args.newest), last if args.trained else 0
    ThermalShow(grounds, args.track, history, stage, plays=not args.trained).run()
    rl.close_window()


if __name__ == "__main__":
    main()
