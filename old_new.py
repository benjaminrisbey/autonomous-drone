"""The position filter of two versions of the program, old against new: speed, and equal results.

    python old_new.py OLD NEW [--policy POLICY] [--drones 32768]

Run it with the project's own Python. OLD and NEW are the folders of the two versions. Each runs in a program of its own.
1. The old one flies drones by camera and writes down, for some pictures, what its filter knew
   before and after. It also works that out with double precision, which is as good as exact.
2. The new one starts from the same places, and its answers are held against the exact ones too.
3. Each flies and learns some training updates, by the clock, twice in turn.
4. A profile shows where the new one's time goes.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch

OF_FILTER = ("cov", "astray", "strength", "delay", "drag", "unfit", "flown")
OF_MODEL = ("position", "velocity", "attitude", "rate", "on_ground")
FIRST, EVERY, MOST = 5, 37, 8  # the pictures written down
ROWS = 4096  # and how many drones of each


def built(device, n, policy, off_m=0.03):
    from air65.navigation.joint_sight import JointSight
    from air65.physics.fast import FastSim
    from air65.physics.sim import Sim
    from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
    from air65.pilots.options import tuned
    from air65.pilots.policy import Policy
    from air65.pilots.real import EXACT, REAL, fleet
    from air65.tracks.circuit import load
    from air65.tracks.circuit_race import CircuitRace

    torch.manual_seed(0)
    conditions = replace(REAL, joint_off_m=off_m)
    kind = FastSim if device == "cuda" else Sim
    sim = kind(fleet(tuned("simulator"), n, conditions, 0), n, device=device)
    race = CircuitRace(sim, load(["track1", "track2"]).to(device), seed=0)
    race.restart(torch.ones(n, dtype=torch.bool, device=device))
    policy = Policy.load(policy, CIRCUIT_LOOK).to(device)
    return race, policy, JointSight(race, policy.wants, conditions, 5), EXACT, CircuitLink


def put(f, was, dtype):
    for name in OF_FILTER:
        setattr(f, name, was[name].to(dtype))
    for name in OF_MODEL:
        value = was[name]
        setattr(f.model, name, value.to(dtype) if value.is_floating_point() else value)


def corrected(f, was, dtype, compiled=True):
    """What the filter makes of a picture: place to covariance, in one row for each drone."""
    from air65.vision.detector import Found

    put(f, was, dtype)
    readout, f.readout = f.readout, f.readout.to(dtype)
    eye, f.eye = f.eye, f.eye.to(dtype)
    found = Found(*(x.to(dtype) for x in was["found"]))
    how = f._correct_by_points if compiled else type(f)._correct_by_points.__get__(f)
    b, astray = how(found, was["points"].to(dtype), was["mask"])
    f.readout, f.eye = readout, eye
    moved = (b.position, b.velocity, b.rate, b.strength[:, None], b.delay[:, None])
    moved = (*moved, b.drag[:, None], astray.flatten(1))
    return torch.cat(moved, 1).double().cpu(), b.cov.double().cpu(), b.used.cpu(), b.attitude.cpu()


def drifted(f, was, dtype):
    """Its covariance one radio frame on."""
    put(f, was, dtype)
    f.model.set_mass(f.mass * torch.exp(-f.strength))
    f.model.set_drag(torch.exp(f.drag))
    before = {k: v.to(dtype) if v.is_floating_point() else v for k, v in was["before"].items()}
    cov, _ = f._doubt(before["attitude"], before["rate"], before["velocity"], was["change"])
    return cov.double().cpu()


@torch.no_grad()
def record(args, device):
    race, policy, sight, exact, link = built(device, args.drones, args.policy)
    truth, f, kept, drifts = link(race, policy.wants, exact), sight.filter, [], []
    rows = slice(0, ROWS)
    real, drift, calls = f.correct_by_points, f._drift_on, [0, 0]

    def state():
        was = {name: getattr(f, name)[rows].clone() for name in OF_FILTER}
        return was | {name: getattr(f.model, name)[rows].clone() for name in OF_MODEL}

    def correct(found, points, mask):
        calls[0] += 1
        if calls[0] >= FIRST and (calls[0] - FIRST) % EVERY == 0 and len(kept) < MOST:
            was = state()
            was["found"] = tuple(
                getattr(found, x)[rows].clone() for x in ("spot", "middle", "sure")
            )
            was["points"], was["mask"] = points[rows].clone(), mask[rows].clone()
            kept.append(was)
        real(found, points, mask)

    def drift_on(before, change, moving):
        calls[1] += 1
        if calls[1] % 61 == 0 and len(drifts) < MOST:
            was = state()
            was["before"] = {k: v[rows].clone() for k, v in before.items()}
            drifts.append(was | {"change": change[rows].clone()})
        drift(before, change, moving)

    f.correct_by_points, f._drift_on = correct, drift_on
    while len(kept) < MOST or len(drifts) < MOST:
        sight.see()
        action = policy.act(truth.see())
        truth.send(action)
        race.step(sight.send(action))
    few = built(device, min(ROWS, args.drones), args.policy)[2].filter
    answers = [
        (corrected(few, was, torch.float64, compiled=False), corrected(few, was, torch.float32))
        for was in kept
    ]
    turned = [drifted(few, was, torch.float32) for was in drifts]
    torch.save({"kept": kept, "answers": answers, "drifts": drifts, "turned": turned}, args.file)


def apart(one, other, exact):
    """How far two answers are from each other for each drone: beliefs in standard errors, the
    covariance as a share, the worst of each."""
    spread = exact[1].diagonal(dim1=1, dim2=2).clamp(min=1e-12).sqrt()
    order = torch.cat((torch.arange(6), torch.arange(9, spread.shape[1])))  # without the attitude
    move = ((one[0] - other[0]).abs() / spread[:, order]).amax(1)
    cov = (one[1] - other[1]).abs() / (spread[:, :, None] * spread[:, None])
    return torch.stack((move, cov.amax((1, 2))), 1)


@torch.no_grad()
def check(args, device):
    data = torch.load(args.file, map_location=device)
    n = len(data["kept"][0]["cov"])
    f = built(device, n, args.policy)[2].filter
    old, new, both, others, pictures = [], [], [], 0, 0
    for was, (exact, before) in zip(data["kept"], data["answers"], strict=True):
        exact, before = (tuple(x.cpu() for x in a) for a in (exact, before))
        now = corrected(f, was, torch.float32)
        saw = exact[2] > 0
        same = (before[2] == now[2]) & (before[2] == exact[2])
        others, pictures = others + int((saw & ~same).sum()), pictures + int(saw.sum())
        same = same & saw
        old.append(apart(before, exact, exact)[same])
        new.append(apart(now, exact, exact)[same])
        both.append(apart(now, before, exact)[same])
    print(
        f"{pictures} pictures with joints in them. In {others} the three used different numbers of joints."
    )
    names = ("old from exact", old), ("new from exact", new), ("new from old", both)
    for name, off in names:
        off = torch.cat(off)
        of = [
            [float(off[:, i].kthvalue(max(1, int(q * len(off))))[0]) for q in (0.5, 0.999, 1)]
            for i in range(2)
        ]
        print(
            f"{name:15} beliefs, standard errors: typical {of[0][0]:.1e}, 1 in 1,000 "
            f"{of[0][1]:.1e}, worst {of[0][2]:.1e}; covariance, share: {of[1][0]:.1e}, "
            f"{of[1][1]:.1e}, {of[1][2]:.1e}"
        )
    off = []
    for was, before in zip(data["drifts"], data["turned"], strict=True):
        before, now = before.cpu(), drifted(f, was, torch.float32)
        spread = before.diagonal(dim1=1, dim2=2).clamp(min=1e-12).sqrt()
        off.append(((now - before).abs() / (spread[:, :, None] * spread[:, None])).amax((1, 2)))
    print(
        f"one radio frame on, covariance new from old, share: worst {float(torch.cat(off).max()):.1e}"
    )


def learning(args):
    """A training as train_circuit.py makes it, once everything is compiled."""
    from air65.navigation.joint_sight import JointSight
    from air65.training.ppo import Learner
    from air65.training.train_circuit import CircuitEnv, Crashes, Lesson

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    lesson = Lesson(("track1", "track2"), drones=args.drones, by_camera=True, carry_on=args.policy)
    policy, race = lesson.policy(), lesson.race(0)
    policy = policy.to(race.sim.device)
    sight = JointSight(race, policy.wants, lesson.conditions, 0)
    env = CircuitEnv(race, sight, Crashes().last, 0.0, None, 0.0)
    folder = tempfile.TemporaryDirectory()
    learner = Learner(env, policy, Path(folder.name) / "speed.pt", repr(lesson))
    for _ in range(3):
        learner.fly()
        learner.improve(1.0, 0.0)
    return learner, sight.filter, folder


def clock(args, device):
    """Training updates, and one picture and one radio frame of the filter by themselves."""
    learner, f, folder = learning(args)

    def timed(what, times):
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(times):
            what()
        torch.cuda.synchronize()
        return (time.perf_counter() - began) / times

    with folder:
        torch.cuda.reset_peak_memory_stats()
        fly = timed(learner.fly, args.updates)
        learn = timed(lambda: learner.improve(1.0, 0.0), 5)
        used = torch.cuda.max_memory_allocated() / 1e9
        pictures, frames = [], []
        correct, drift = f.correct_by_points, f._drift_on
        f.correct_by_points = lambda *a: (pictures.append(a), correct(*a))
        f._drift_on = lambda *a: (frames.append(a), drift(*a))
        learner.fly()
        f.correct_by_points, f._drift_on = correct, drift
        with torch.no_grad():
            picture = timed(lambda: f._correct_by_points(*pictures[-1]), 100)
            frame = timed(lambda: drift(*frames[-1]), 100)
    print(
        f"an update: flying {fly:.3f} s, learning {learn:.3f} s; at most {used:.2f} GB in use; "
        f"the filter alone: a picture {1000 * picture:.2f} ms, a radio frame {1000 * frame:.2f} ms"
    )


def profile(args, device):
    """Where the time of flying goes now, by operation."""
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as watched

    learner, _, folder = learning(args)
    with folder:
        with watched(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as seen:
            learner.fly()
            torch.cuda.synchronize()
    table = seen.key_averages().table(
        sort_by="self_device_time_total", row_limit=25, max_name_column_width=70
    )
    print(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--policy", type=Path, help="who flies, if not policies/pipes.pt")
    parser.add_argument("--drones", type=int, default=32768)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--part", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.policy = args.policy or args.new / "policies" / "pipes.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.part:
        {"record": record, "check": check, "clock": clock, "profile": profile}[args.part](
            args, device
        )
        return

    def run(where, part, file):
        env = os.environ | {"PYTHONPATH": str(where.resolve() / "src")}
        words = [args.old, args.new, "--policy", args.policy.resolve(), "--drones", args.drones]
        words += ["--updates", args.updates, "--file", file, "--part", part]
        subprocess.run([sys.executable, __file__, *map(str, words)], env=env, check=True)

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "pictures.pt"
        run(args.old, "record", file)
        run(args.new, "check", file)
    if device == "cuda":
        for name, where in (
            ("old", args.old),
            ("new", args.new),
            ("old", args.old),
            ("new", args.new),
        ):
            print(f"{name}: ", end="", flush=True)
            run(where, "clock", "-")
        run(args.new, "profile", "-")


if __name__ == "__main__":
    main()
