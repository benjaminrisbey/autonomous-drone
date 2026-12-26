"""All that is particular to Slurm, the program that shares a cluster out: how trainings are put in
its queue, and how it says what became of them. A cluster with another one needs another such file.
"""

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass

from .site import Site, Value

SENT = "sent"  # the folder there with a folder for each time that something was sent
LIST = "list"  # in such a folder: a line for each training, with its name, code and environment
SCRIPT = "job.sh"
OURS = "air65-"  # what our jobs are called there, before the name of their folder in SENT

# Lines of bash that print the queue: a line for each job of this account, whatever a person there
# has set for squeue. What it is called comes last, since a job that isn't ours may have any name.
QUEUE = """unset ${!SQUEUE_@}
squeue --noheader --array --user="$(id -un)" --format='queue %i|%T|%L|%N|%r|%j'"""
STOP = "scancel"
# What can be asked for there. For people to read, so whatever fails is left out.
ABOUT = """
sinfo --version
echo; echo 'Partitions: name, longest job, machines, cores and memory (MB) of each, cards'
sinfo --format='%P|%l|%D|%c|%m|%G' | column -t -s '|'
echo; echo 'What you may ask for: account, partition, quality of service'
sacctmgr --noheader --parsable2 show assoc user="$(id -un)" format=account,partition,qos
"""

# It has a machine, though it may not get on just now.
_GOING = {
    *("RUNNING", "CONFIGURING", "COMPLETING", "STAGE_OUT", "SIGNALING"),
    *("SUSPENDED", "STOPPED", "RESIZING"),
}
# Why it keeps a job waiting, in our words. Any other reason is passed on in its own.
_REASONS = {
    "None": "",
    "BeginTime": "it starts again in a minute or two",
    "Priority": "others are before it in the queue",
    "Resources": "no graphics card is free",
    "JobArrayTaskLimit": "as many run already as at_once allows",
    "Dependency": "another job has to end first",
}
_LEFT = re.compile(r"(?:(?:(\d+)-)?(\d+):)?(\d+):(\d+)")


@dataclass(frozen=True)
class Queued:
    """A job in the queue."""

    job: str  # as "1234_5": the sixth of those sent as 1234
    going: bool  # it has a machine
    left_s: float | None = None  # until its time is up
    node: str | None = None
    why: str = ""  # it waits
    place: str | None = None  # as "SENT/5": the sixth in that LIST. None for one that isn't ours


def queued(line: str) -> Queued:
    """Reads a line that QUEUE printed, without its first word."""
    job, state, left, node, reason, name = line.split("|", 5)
    going, (_, _, number) = state in _GOING, job.partition("_")
    return Queued(
        job,
        going,
        left_s(left) if going else None,
        node if going and node else None,
        "" if going else _REASONS.get(reason, reason),
        f"{name.removeprefix(OURS)}/{number}" if name.startswith(OURS) and number else None,
    )


def left_s(told: str) -> float | None:
    """Seconds from "2-03:04:05", "03:04:05" or "04:05". None for UNLIMITED and the like."""
    found = _LEFT.fullmatch(told.strip())
    if not found:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return float(((days * 24 + hours) * 60 + minutes) * 60 + seconds)


def script(site: Site, folder: str, sent: str, count: int, before_it: Sequence[Queued] = ()) -> str:
    """The job that runs `count` trainings, each in a job of its own. `folder` is the site's in
    full, and `sent` the folder in it that has their LIST. `before_it` are ours in the queue: Slurm
    counts how many run at once for each sending alone, so this one takes what they leave of
    at_once, or waits until they are through."""
    room = site.at_once - len(before_it)
    ours: dict[str, Value] = {
        "job-name": f"{OURS}{sent}",
        "array": f"0-{count - 1}%{room if room > 0 else site.at_once}",
        "chdir": folder,
        "output": f"{folder}/{SENT}/{sent}/%a.out",
        "open-mode": "append",
        "signal": f"B:USR1@{site.warn_s}",
        "requeue": True,
    }
    if room <= 0:
        arrays = sorted({each.job.partition("_")[0] for each in before_it})
        ours["dependency"] = ":".join(("afterany", *arrays))
    asked = []
    for name, value in (dict(site.job) | ours).items():
        if value is True:
            asked.append(f"#SBATCH --{name}")
        elif value is not False:
            asked.append(f"#SBATCH --{name}={shlex.quote(str(value))}")
    lines = "\n".join(asked)
    before = "\n".join(site.before)
    return f"""#!/bin/bash -l
{lines}

{before}
read -r name code env < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {SENT}/{sent}/{LIST})
job="${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}"
export PYTHONPATH="$PWD/versions/$code/src"
export XDG_CACHE_HOME="$PWD/cache"
# In place of this script, so that it is the program that Slurm tells when the time is up.
exec "envs/$env/bin/python" -m air65 cluster-job "$name" --job "$job" \\
    --most-starts {site.most_starts} --again "scontrol requeue $job"
"""


def submit(sent: str) -> str:
    """The line of bash that puts what was sent in the queue."""
    return f"sbatch --parsable {SENT}/{sent}/{SCRIPT}"
