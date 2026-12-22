"""How fast FastSim runs on this GPU: python -m air65.speed. Takes about a minute."""

import argparse
import gc
import time

import torch

from .fast import FastSim
from .params import AIR65


def measure(n: int, seconds: float) -> tuple[float, float, float]:
    """Frames a second for all n drones together, seconds to get going, GPU memory in GB."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    sim = FastSim(AIR65, n)
    sim.reset(position=torch.tensor([[0.0, 0.0, -900.0]], device="cuda"))
    sticks = torch.tensor([0.0, 0.0, 0.0, 0.33], device="cuda").repeat(n, 1)
    sim.step(sticks)
    torch.cuda.synchronize()
    warm_up = time.perf_counter() - start

    frames, start = 0, time.perf_counter()
    while (spent := time.perf_counter() - start) < seconds:
        for _ in range(10):
            sim.step(sticks)
        torch.cuda.synchronize()
        frames += 10
    return frames / spent, warm_up, torch.cuda.max_memory_reserved() / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drones", type=int, nargs="+", default=[4**k for k in range(5, 11)])
    parser.add_argument("--seconds", type=float, default=2.0, help="how long to time each")
    args = parser.parse_args()
    print(f"{'drones':>9} {'frames/s':>9} {'drone-frames/s':>15} {'memory':>8} {'warm-up':>8}")
    for n in args.drones:
        rate, warm_up, memory = measure(n, args.seconds)
        print(
            f"{n:9,} {rate:9,.0f} {rate * n / 1e6:13,.1f} M {memory:5.2f} GB {warm_up:6.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
