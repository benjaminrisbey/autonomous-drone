"""As much of Slurm as air65 cluster uses, for one machine and one test. A test has it do its work.

It is called by the names of Slurm's own programs, and keeps its queue in the folder that
STAND_IN_SLURM names.
"""

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

QUEUE = "queue.json"


def read(place: Path) -> dict[str, Any]:
    queue = place / QUEUE
    return json.loads(queue.read_text(encoding="utf-8")) if queue.exists() else {}


def write(place: Path, jobs: dict[str, Any]) -> None:
    (place / QUEUE).write_text(json.dumps(jobs), encoding="utf-8")


def sbatch(place: Path, options: list[str]) -> None:
    (parsable, script) = options
    assert parsable == "--parsable"
    text = Path(script).read_text(encoding="utf-8")
    # Each line as sbatch reads it: words, with quotes round what is one, and # begins a comment.
    lines = re.findall(r"^#SBATCH (.+)$", text, re.MULTILINE)
    words = [word for line in lines for word in shlex.split(line, comments=True)]
    asked: dict[str, str] = {}
    for word in words:
        option, _, value = word.removeprefix("--").partition("=")
        asked[option] = value
    first, last, _at_once = map(int, re.split("[-%]", asked["array"]))
    jobs, counter = read(place), place / "counter"
    number = int(counter.read_text() if counter.exists() else 1000) + 1
    counter.write_text(str(number))
    kept = place / f"{number}.sh"  # Slurm keeps its own copy, too
    kept.write_text(text, encoding="utf-8")
    for task in range(first, last + 1):
        jobs[f"{number}_{task}"] = {
            "state": "PENDING",
            "why": "Priority",
            "script": str(kept),
            "folder": asked["chdir"],
            "output": asked["output"].replace("%a", str(task)),
            "called": asked["job-name"],
        }
    write(place, jobs)
    print(f"{number};a-cluster")


def squeue(place: Path, options: list[str]) -> None:
    (told,) = (option for option in options if option.startswith("--format="))
    assert told == "--format=queue %i|%T|%L|%N|%r|%j"
    for name, job in read(place).items():
        runs = job["state"] == "RUNNING"
        more = ("3:00:00", "gpu01", "None") if runs else ("4:00:00", "", job["why"])
        print("queue " + "|".join((name, job["state"], *more, job["called"])))


def scontrol(place: Path, options: list[str]) -> None:
    (what, name) = options
    assert what == "requeue"
    if (place / "never again").exists():
        sys.exit("Requested operation is presently disabled")
    jobs = read(place)
    jobs[name] |= {"state": "PENDING", "why": "BeginTime"}
    write(place, jobs)


def scancel(place: Path, names: list[str]) -> None:
    write(place, {name: job for name, job in read(place).items() if name not in names})


if __name__ == "__main__":
    programs = {"sbatch": sbatch, "squeue": squeue, "scontrol": scontrol, "scancel": scancel}
    programs[Path(sys.argv[0]).name](Path(os.environ["STAND_IN_SLURM"]), sys.argv[1:])
