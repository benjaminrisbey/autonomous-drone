"""Tries the rule of --rival on trainings that are over: which would it have ended early, and how
good did those turn out? Reads logs only, needs no graphics card and changes nothing.

    uv run python rival_check.py runs runs/machines/*        # from a checkout of this branch
"""

import sys
from itertools import permutations
from pathlib import Path

import torch

from air65.dashboard import lessons
from air65.training.logs import Log
from air65.training.rival import SOONEST, TIMES, lost

SAME = ("circuits", "made_up", "hard", "by_camera", "tune")  # and every condition


def settings(log: Path) -> dict | None:
    progress = log.with_suffix(".progress")
    if not progress.exists():
        return None
    told = torch.load(progress, map_location="cpu", weights_only=True)["settings"]
    try:
        return lessons.flat(lessons.read(told))
    except ValueError:
        return None


runs = {}
for folder in map(Path, sys.argv[1:]):
    for path in sorted(folder.glob("*.log")):
        log = Log()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            log.take(line)
        told = settings(path)
        if told and log.steps and log.tests and "gates" in log.steps[0].values:
            part = [t.finished / t.drones for t in log.tests]
            key = tuple(str(lessons.had(told, k)) for k in SAME)
            key += tuple(f"{k}={v}" for k, v in sorted(told.items()) if k.startswith("conditions."))
            runs[path.stem] = (key, log.steps, sum(part) / len(part), bool(told.get("carry_on")))
print(f"{len(runs)} trainings that were finished and tested")


def told(name: str) -> str:
    return f"{name} ({runs[name][2]:.1%})"


# For every two of the same tracks and conditions: when the new one would first have been this many
# times worse than the other, and whether it turned out as good in the end after all.
for times in (1.5, 2.0, 2.5, 3.0, 4.0):
    pairs, right, wrong, saved = 0, [], [], 0.0
    for rival, new in permutations(runs, 2):
        (key, its, its_end, _), (same, steps, end, went_on) = runs[rival], runs[new]
        if key != same:
            continue
        pairs += 1
        updates = steps[-1].update
        for step in steps:
            share = step.update / updates
            if share < (SOONEST if went_on else 0.7):
                continue
            mine, other = lost(steps, updates, share), lost(its, its[-1].update, share)
            if mine is not None and other is not None and mine > times * other:
                says = f"{told(new)} against {told(rival)} at {share:.0%}: {mine / other:.1f} times"
                (wrong if end >= its_end - 0.01 else right).append(says)
                saved += 1 - share
                break
    print(f"\n{times:g} times: {pairs} pairs, {len(right)} ended rightly, {len(wrong)} wrongly")
    print(f"  {saved:.1f} trainings' worth of time saved")
    for says in wrong if times != TIMES else [*wrong, "-- rightly:", *right]:
        print("  " + says)
