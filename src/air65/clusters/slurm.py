"""All that is particular to Slurm, the program that shares a cluster out: how trainings are put in
its queue, and how it says what became of them. A cluster with another one needs another such file.
"""

import re
from dataclasses import dataclass

from .record import RUNS
from .site import Site, Value

SENT = "sent"  # the folder there with a folder for each time that something was sent
LIST = "list"  # in such a folder: a line for each training, with its name, code and environment
SCRIPT = "job.sh"
ID = "id"  # the scheduler's name for all of them together

# Lines of bash that print the queue: a line for each job of ours that waits or runs.
QUEUE = """squeue --noheader --array --user="$(id -un)" --format='queue %i|%T|%L|%N|%r'"""
STOP = "scancel"
# What can be asked for there. For people to read, so whatever fails is left out.
ABOUT = """
sinfo --version
echo; echo 'Partitions: name, longest job, machines, cores and memory (MB) of each, cards'
sinfo --format='%P|%l|%D|%c|%m|%G' | column -t -s '|'
echo; echo 'What you may ask for: account, partition, quality of service'
sacctmgr --noheader --parsable2 show assoc user="$(id -un)" format=account,partition,qos
"""

_GOING = {"RUNNING", "CONFIGURING", "COMPLETING", "STAGE_OUT", "SIGNALING"}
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

    @property
    def place(self) -> tuple[str, int] | None:
        return place_of(self.job)


def place_of(job: str) -> tuple[str, int] | None:
    """What a job was sent as, and which of those it is. None for one that isn't ours."""
    together, _, number = job.partition("_")
    return (together, int(number)) if number.isdigit() else None


def queued(line: str) -> Queued:
    """Reads a line that QUEUE printed, without its first word."""
    job, state, left, node, reason = line.split("|", 4)
    going = state in _GOING
    return Queued(
        job,
        going,
        left_s(left) if going else None,
        node if going and node else None,
        "" if going else _REASONS.get(reason, reason),
    )


def left_s(told: str) -> float | None:
    """Seconds from "2-03:04:05", "03:04:05" or "04:05". None for UNLIMITED and the like."""
    found = _LEFT.fullmatch(told.strip())
    if not found:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return float(((days * 24 + hours) * 60 + minutes) * 60 + seconds)


def script(site: Site, folder: str, sent: str, count: int) -> str:
    """The job that runs `count` trainings, each in a job of its own. `folder` is the site's in
    full, and `sent` the folder in it that has their LIST."""
    ours: dict[str, Value] = {
        "job-name": f"air65-{sent}",
        "array": f"0-{count - 1}%{site.at_once}",
        "chdir": folder,
        "output": f"{folder}/{SENT}/{sent}/%a.out",
        "open-mode": "append",
        "signal": f"B:USR1@{site.warn_s}",
        "requeue": True,
    }
    asked = []
    for name, value in (dict(site.job) | ours).items():
        if value is True:
            asked.append(f"#SBATCH --{name}")
        elif value is not False:
            asked.append(f"#SBATCH --{name}={value}")
    lines = "\n".join(asked)
    before = "\n".join(site.before)
    return f"""#!/bin/bash -l
{lines}

{before}
read -r name code env < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {SENT}/{sent}/{LIST})
job="${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}"
export PYTHONPATH="$PWD/versions/$code/src${{PYTHONPATH:+:$PYTHONPATH}}"
export XDG_CACHE_HOME="$PWD/cache"
# In place of this script, so that it is the program that Slurm tells when the time is up.
exec "envs/$env/bin/python" -m air65 cluster-job "$name" --job "$job" \\
    --most-starts {site.most_starts} --again "scontrol requeue $job"
"""


def submit(sent: str) -> str:
    """Lines of bash that put what was sent in the queue, and keep what Slurm calls it."""
    place = f"{SENT}/{sent}"
    return f"""mkdir -p {RUNS}
told=$(sbatch --parsable {place}/{SCRIPT})
echo "${{told%%;*}}" > {place}/{ID}
echo "${{told%%;*}}"
"""
