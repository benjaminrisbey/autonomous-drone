"""Write a page that replays a race round a circuit of pipes, with slow motion:

    air65 replay runs/track1.pt --circuit track1 --out race.html

With --by-camera they only know what they can see, and --random 7 makes up a circuit from that
number. --tune, --video and --sticks are as in train_circuit.py.

Give it several policies and they race each other, each in its own colour. The page draws with
three.js from a CDN, so the browser needs the internet.
"""

import argparse
import base64
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from air65.navigation.joint_sight import JointSight
from air65.paths import MODEL
from air65.physics.sim import STICK_HZ
from air65.pilots.circuit_link import CircuitLink
from air65.pilots.options import add_drone_options, conditions_from, tuned
from air65.records.pages import filled
from air65.tracks.circuit import JOINT_RADIUS_M, PIPE_RADIUS_M, Circuits, load
from air65.tracks.circuit_race import LAPS_TIMED
from air65.tracks.layouts import about, names
from air65.tracks.random_circuits import HARD, PLAIN, random_circuits

from .racers import USUAL, Given, Racers

PAGE = Path(__file__).with_name("replay.html")
SAVE_EVERY = 2  # radio frames for each picture: 50 a second
FINER = (1000.0,) * 3 + (32767.0,) * 4  # millimetres, and quaternions, as 16-bit whole numbers


@torch.no_grad()
def fly(
    policy: Path, circuits: Circuits, drones: int, seconds: float, given: Given = USUAL
) -> dict[str, Any]:
    """One team's flight, from a standstill, as the page takes it."""
    racers = Racers(policy, circuits, drones, given)
    sim, race = racers.race.sim, racers.race
    poses, laps, ended = [], [[] for _ in range(drones)], [None] * drones
    done = torch.zeros(drones, dtype=torch.bool, device=sim.device)
    for frame in range(int(seconds / sim.stick_dt)):
        if frame % SAVE_EVERY == 0:
            poses.append(torch.cat((sim.position, sim.attitude), -1))
        last = race.starts_of_laps[:, 0].clone()
        out = racers.step()
        for i in (out.done & ~done).nonzero()[:, 0].tolist():
            ended[i] = round((frame + 1) * sim.stick_dt, 2)
        done |= out.done
        new = race.starts_of_laps[:, 0]
        for i in ((new != last) & ~new.isnan() & ~done).nonzero()[:, 0].tolist():
            laps[i].append(round(new[i].item(), 3))
    return {"name": policy.stem, "poses": _packed(torch.stack(poses)), "laps": laps, "ended": ended}


def _packed(poses: Tensor) -> str:
    whole = (poses * torch.tensor(FINER).to(poses)).round().clamp(-32767, 32767)
    return base64.b64encode(whole.short().cpu().numpy().tobytes()).decode()


def replay(
    policies: list[Path],
    circuit: str | int,  # its name, or the seed of a random one
    drones: int,
    seconds: float,
    hard: bool = False,  # what kind of random one
    given: Given = USUAL,  # to every team alike
) -> str:
    """The whole page."""
    if isinstance(circuit, int):
        circuits = random_circuits(1, circuit, HARD if hard else PLAIN)
        titles = {"title": f"Random track {circuit}", "records": {}}
    else:
        circuits, titles = load([circuit]), about(circuit)
    race = titles | {
        "lapsTimed": LAPS_TIMED,
        "pipes": circuits.pipes[0].tolist(),
        "joints": circuits.joints[0].tolist(),
        "pipeRadius": PIPE_RADIUS_M,
        "jointRadius": JOINT_RADIUS_M,
        "guide": circuits.guide[0, ::4].tolist(),
        "low": circuits.low[0].tolist(),
        "high": circuits.high[0].tolist(),
        "dt": SAVE_EVERY / STICK_HZ,
        "drones": drones,
        "teams": [fly(policy, circuits, drones, seconds, given) for policy in policies],
    }
    model = "data:model/gltf-binary;base64," + base64.b64encode(MODEL.read_bytes()).decode()
    return filled(PAGE, MODEL=model, RACE=race)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--circuit", choices=names(), default="track1")
    parser.add_argument("--random", type=int, metavar="SEED", help="a random circuit instead")
    parser.add_argument("--hard", action="store_true", help="make that as hard as real ones")
    parser.add_argument("--drones", type=int, default=16, help="for each policy")
    parser.add_argument("--seconds", type=float, default=25.0)
    add_drone_options(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/race.html"))
    args = parser.parse_args()
    circuit = args.circuit if args.random is None else args.random
    given = Given(
        conditions_from(args),
        drone=tuned(args.tune),
        link=JointSight if args.by_camera else CircuitLink,
    )
    page = replay(args.policies, circuit, args.drones, args.seconds, hard=args.hard, given=given)
    args.out.write_text(page, encoding="utf-8")
    print(f"Open {args.out} in a browser.")


if __name__ == "__main__":
    main()
