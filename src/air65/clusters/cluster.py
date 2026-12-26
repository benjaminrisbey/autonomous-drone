"""Runs trainings on a cluster, and brings back what they write.

    air65 cluster about my-cluster.toml
    air65 cluster send my-cluster.toml first-batch.toml --show
    air65 cluster send my-cluster.toml first-batch.toml
    air65 cluster fetch my-cluster.toml --every 60
    air65 cluster stop my-cluster.toml first-batch-calm-s0

In that order: they say what the cluster has, show what a batch would start, start it or go on with
it, bring back what is new every minute, and end a training.

The first file says what is particular to the cluster (cluster.example.toml), the second which
trainings to run (first-batch.toml). It needs nothing but ssh to the cluster, with rsync at both
ends, and Slurm there. What comes back goes to runs/machines, for the dashboard.
"""

import argparse
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import batch, slurm
from .far import Far, UnreachableError
from .fetch import MACHINES, Seen, fetch, look
from .record import RUNNING, STATES, STOPPED
from .send import Code, send
from .site import RefusedError, Site

LEAST_EVERY_S = 30.0  # a login node is shared
MOST_WAIT_S = 1800.0  # where the wait stops growing while a cluster doesn't answer or let us in


def about(far: Far) -> None:
    """Shows what somebody has to know who fills in the settings file."""
    print(f"The folder there is {far.folder()}")
    print(far.run(f"df -h . | tail -n 1\nset +e\n{slurm.ABOUT}\ntrue"))


def show(site: Site, path: Path) -> None:
    wanted = batch.read(path)
    print(f"{len(wanted)} trainings, {site.at_once} at a time:\n")
    for each in wanted:
        print(f"{each.name}\n  air65 {shlex.join(each.command)}")
        for given in each.given:
            print(f"  with {', '.join(name for name, _ in given.files)}")
    job = slurm.script(site, site.folder, f"{path.stem}-TIME", len(wanted))
    print(f"\nThe job that would run them:\n\n{job}")


def start(far: Far, path: Path, new_code: bool = False) -> None:
    wanted, code = batch.read(path), Code.here()
    print(f"Sending {len(wanted)} trainings to {far.site.name}, with the code of {code.commit}.")
    print("The first time that also installs Python and torch there, which takes some minutes.")
    done = send(far, far.folder(), path.stem, wanted, code, new_code)
    asked = {each.name: list(each.command) for each in wanted}
    for name, state in done.leave.items():
        print(f"  {name} is {state} already")
    for record in done.start:
        if (record.code, record.command) != (code.commit, asked[record.name]):
            print(f"  {record.name} goes on as it began, with its files and {record.code}")
    if done.start:
        print(f"{len(done.start)} are in the queue: {', '.join(r.name for r in done.start)}")
    else:
        print("There is nothing left to start.")


def stop(far: Far, names: list[str]) -> None:
    """Ends these, whether they run or wait."""
    seen = look(far)
    if unknown := [name for name in names if name not in seen.records]:
        raise RefusedError(f"{far.site.name} has no training called {', '.join(unknown)}")
    jobs = {name: seen.queue[name] for name in names if name in seen.queue}
    if not jobs:
        print("None of them is running or waiting.")
        return
    waited = (
        replace(seen.records[name], state=STOPPED, why="it was ended while it waited")
        for name, job in jobs.items()
        if not job.going  # what runs writes that itself
    )
    ending = f"{slurm.STOP} {' '.join(job.job for job in jobs.values())}"
    far.run("\n".join([ending, *(each.saving() for each in waited)]))
    print(f"Ended: {', '.join(jobs)}. Sending their batch again goes on with them.")


def line(seen: Seen, name: str) -> str:
    """What is to be said of a training, on one line."""
    state, why = seen.state(name)
    job, record = seen.queue.get(name), seen.records[name]
    said = [why] if why else []
    if state == RUNNING:
        said.append(f"on {record.node or (job and job.node) or 'a machine'}")
        if job and job.left_s is not None:
            said.append(f"{job.left_s / 3600:.1f} h left of this job")
    if record.tries > 1:
        said.append(f"started {record.tries} times")
    return f"{name}: {state}{', ' if said else ''}{', '.join(said)}"


def keep_fetching(far: Far, machines: Path, every_s: float | None) -> None:
    """Fetches once, or for as long as it is left running. Then it says only what has changed."""
    folder, states, first, wait_s = far.folder(), dict[str, str](), True, every_s
    while True:
        try:
            seen = fetch(far, folder, machines, every_s)
        except UnreachableError as error:
            if first:
                raise
            if wait_s is not None and wait_s < MOST_WAIT_S:
                wait_s = min(2 * wait_s, MOST_WAIT_S)
            print(f"{time.strftime('%H:%M')} {error}", file=sys.stderr, flush=True)
        else:
            now = {name: seen.state(name)[0] for name in seen.records}
            for name in sorted(now):
                if states.get(name) != now[name]:
                    print(f"{time.strftime('%H:%M')} {line(seen, name)}", flush=True)
            if first:
                counts = [f"{n} {s}" for s in STATES if (n := list(now.values()).count(s))]
                print(
                    f"{', '.join(counts) or 'No trainings'}. They are in "
                    f"{machines / far.site.slug}",
                    flush=True,
                )
            states, first, wait_s = now, False, every_s
        if wait_s is None:
            return
        far.unattended = True
        time.sleep(wait_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    actions = parser.add_subparsers(dest="action", required=True)
    helps = {
        "about": "say what the cluster has, for filling in its settings file",
        "send": "start the trainings of a batch, or go on with those that are not through",
        "fetch": "bring back what the trainings have written",
        "stop": "end some trainings",
    }
    taking = {name: actions.add_parser(name, help=said) for name, said in helps.items()}
    for action in taking.values():
        action.add_argument("site", type=Path, help="the settings file of the cluster")
    taking["send"].add_argument("batch", type=Path, help="the file with the trainings")
    taking["send"].add_argument("--show", action="store_true", help="only show what would start")
    taking["send"].add_argument(
        "--new-code",
        action="store_true",
        help="with this commit's code also for those that have learned with an earlier one",
    )
    taking["fetch"].add_argument(
        "--every", type=float, metavar="SECONDS", help="go on fetching; Ctrl-C ends it"
    )
    taking["fetch"].add_argument("--into", type=Path, default=MACHINES, metavar="FOLDER")
    taking["stop"].add_argument("names", nargs="+", metavar="NAME")
    args = parser.parse_args()
    try:
        far = Far(Site.read(args.site))
        if args.action == "about":
            about(far)
        elif args.action == "send" and args.show:
            show(far.site, args.batch)
        elif args.action == "send":
            start(far, args.batch, args.new_code)
        elif args.action == "stop":
            stop(far, args.names)
        else:
            if args.every is not None and args.every < LEAST_EVERY_S:
                raise RefusedError(f"--every has to be at least {LEAST_EVERY_S:.0f} seconds")
            keep_fetching(far, args.into, args.every)
    except (RefusedError, UnreachableError) as error:
        sys.exit(f"air65 cluster: {error}")
    except KeyboardInterrupt:
        print()
        if args.action != "fetch" or args.every is None:
            sys.exit(130)


if __name__ == "__main__":
    main()
