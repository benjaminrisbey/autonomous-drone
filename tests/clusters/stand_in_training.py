"""In place of air65 train-circuit where there is no graphics card: it takes a few of its options,
prints and saves as it does, and goes on with --resume."""

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuits", nargs="+", default=["track1"])
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--drones", type=int, default=64)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--carry-on", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = {name: str(value) for name, value in vars(args).items() if name != "resume"}
    kept, done = args.out.with_suffix(".progress"), 0
    if args.resume and kept.exists():
        saved = json.loads(kept.read_text(encoding="utf-8"))
        assert saved["settings"] == settings
        done = saved["updates"]
        print(f"resuming after {done} s, update {done}", flush=True)
    if args.carry_on:
        print(f"from {args.carry_on.read_text(encoding='utf-8')}", flush=True)
    if args.entropy > 1:
        raise ValueError("that is no training")
    args.out.parent.mkdir(exist_ok=True)
    while done < args.updates:
        time.sleep(0.1)
        done += 1
        for path in (args.out, kept):
            part = path.with_suffix(path.suffix + ".part")
            told = {"settings": settings, "updates": done}
            part.write_text(json.dumps(told), encoding="utf-8")
            part.replace(path)
        print(f"{done:5} s  update {done:5}   1.0 M frames/s  each second: reward 1.0", flush=True)
    print("tested", file=sys.stderr)


if __name__ == "__main__":
    main()
