"""Runs trainings on Modal, which rents out graphics cards by the second, and brings back what they
write.

    air65 modal send my-modal.toml first-batch.toml --show
    air65 modal send my-modal.toml first-batch.toml
    air65 modal compare my-modal.toml modal-trial.toml --cards A10 A100-40GB --hours 0.3
    air65 modal fetch my-modal.toml --every 60
    air65 modal stop my-modal.toml first-batch-calm-s0

In that order: they show what a batch would start and what it can cost at most, start it or go on
with it, run the same trainings on several kinds of card, bring back what is new every minute, and
end a training. `modal setup` logs in, once on each computer.

The first file says which card and how much may be spent (modal.example.toml), the second which
trainings to run, as for `air65 cluster`. What comes back goes to runs/machines, for the dashboard.
"""

import argparse
import json
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from air65.paths import write_whole

from . import batch
from .batch import Wanted
from .far import UnreachableError
from .fetch import MACHINES, STATE, Seen
from .modal_far import ModalFar
from .modal_site import CARDS, ModalSite
from .record import RUNNING, STATES
from .send import VERSIONS, Code, Plan, pack, plan
from .site import RefusedError

LEAST_EVERY_S = 30.0
_UPDATE = re.compile(r"^\s*(\d+) s +update +(\d+) ", re.MULTILINE)


def show(site: ModalSite, wanted: Sequence[Wanted]) -> None:
    for each in wanted:
        print(f"{each.name}\n  air65 {shlex.join(each.command)}")
        for given in each.given:
            print(f"  with {', '.join(name for name, _ in given.files)}")
    print(f"\n{len(wanted)} trainings, {site.at_once} at a time, on {site.card}.")
    print(f"They can cost ${site.check(len(wanted)):.2f} at most.")


def send(far: ModalFar, wanted: Sequence[Wanted], code: Code) -> Plan:
    """Starts what is not through yet of these trainings."""
    doing = plan(wanted, far.look(), code.commit, code.environment())
    if not doing.start:
        return doing
    far.site.check(len(doing.start))
    for record in doing.start:
        record.card = far.site.card
    with tempfile.TemporaryDirectory(prefix="air65-") as made:
        code.unpack(Path(made) / VERSIONS / code.commit)
        pack(Path(made), doing.start, wanted)
        far.send(Path(made))
    far.start(doing.start, code)
    return doing


def start(far: ModalFar, wanted: Sequence[Wanted], code: Code) -> None:
    print(f"Sending {len(wanted)} trainings to {far.site.card}, with the code of {code.commit}.")
    done = send(far, wanted, code)
    for name, state in done.leave.items():
        print(f"  {name} is {state} already")
    if done.start:
        print(f"{len(done.start)} are started: {', '.join(r.name for r in done.start)}")
        print(f"They can cost ${far.site.check(len(done.start)):.2f} at most.")
    else:
        print("There is nothing left to start.")


def compare(site: ModalSite, path: Path, cards: Sequence[str]) -> None:
    """Runs a batch on each of these cards, each time under names of its own."""
    wanted, code = batch.read(path), Code.here()
    sites = [site.but(card, None) for card in cards]
    most = sum(each.dollars(each.most_hours * 3600) * len(wanted) for each in sites)
    if most > site.most_dollars:
        raise RefusedError(
            f"that could cost ${most:.2f}, and most_dollars is ${site.most_dollars:.2f}"
        )
    for each in sites:
        named = [replace(one, name=f"{one.name}-{each.card.lower()}") for one in wanted]
        start(ModalFar(each), named, code)


def stop(far: ModalFar, names: Sequence[str]) -> None:
    seen = far.look()
    if unknown := [name for name in names if name not in seen.records]:
        raise RefusedError(f"Modal has no training called {', '.join(unknown)}")
    calls = {name: seen.queue[name].job for name in names if name in seen.queue}
    if not calls:
        print("None of them is running or waiting.")
        return
    far.stop(list(calls.values()))
    print(f"Ended: {', '.join(calls)}. Sending their batch again goes on with them.")


def fetch(far: ModalFar, machines: Path, every_s: float | None) -> Seen:
    """Brings what is new."""
    here, seen = machines / far.site.slug, far.look()
    far.bring(seen.wanted(here), seen, here)
    # Last, so that whoever reads it finds the files that it speaks of.
    write_whole(json.dumps(seen.told(far.site.name, every_s), indent=1) + "\n", here / STATE)
    return seen


def an_update_s(log: str) -> float | None:
    """How long an update takes, by a training's log. The first lines are left out, since the first
    updates are slow, and so is whatever came before the last start."""
    lines = [(int(s), int(n)) for s, n in _UPDATE.findall(log.rpartition("resuming after")[2])]
    if len(lines) < 4:
        return None
    (began, first), (ended, last) = lines[1], lines[-1]
    return (ended - began) / (last - first) if last > first else None


def line(site: ModalSite, seen: Seen, name: str, here: Path) -> str:
    """What is to be said of a training, on one line."""
    record, (state, why) = seen.records[name], seen.state(name)
    said = [state, *([why] if why else [])]
    if record.card in CARDS and record.trained_s:
        said.append(f"{record.trained_s / 60:.0f} min on {record.card}")
        said.append(f"about ${site.dollars(record.trained_s, record.card):.2f}")
    log = here / f"{name}.log"
    if log.exists() and (took := an_update_s(log.read_text(encoding="utf-8", errors="replace"))):
        said.append(f"{took:.2f} s an update")
    return f"{name}: {', '.join(said)}"


def keep_fetching(far: ModalFar, machines: Path, every_s: float | None) -> None:
    """Fetches once, or until nothing runs or waits any more. Says what has changed."""
    here, states = machines / far.site.slug, dict[str, str]()
    while True:
        try:
            seen = fetch(far, machines, every_s)
        except UnreachableError as error:
            if every_s is None or not states:
                raise
            print(f"{time.strftime('%H:%M')} {error}", file=sys.stderr, flush=True)
        else:
            now = {name: seen.state(name)[0] for name in seen.records}
            for name in sorted(now):
                if states.get(name) != now[name] or now[name] == RUNNING:
                    said = line(far.site, seen, name, here)
                    print(f"{time.strftime('%H:%M')} {said}", flush=True)
            if not states:
                counts = [f"{n} {s}" for s in STATES if (n := list(now.values()).count(s))]
                print(f"{', '.join(counts) or 'No trainings'}. They are in {here}", flush=True)
            states = now
            if not seen.queue:
                return
        if every_s is None:
            return
        time.sleep(every_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].replace("\n", " "))
    actions = parser.add_subparsers(dest="action", required=True)
    helps = {
        "send": "start the trainings of a batch, or go on with those that are not through",
        "compare": "run a batch on several kinds of card, to see which is the cheapest",
        "fetch": "bring back what the trainings have written",
        "stop": "end some trainings",
    }
    taking = {name: actions.add_parser(name, help=said) for name, said in helps.items()}
    for action in taking.values():
        action.add_argument("site", type=Path, help="the settings file")
    for name in ("send", "compare"):
        taking[name].add_argument("batch", type=Path, help="the file with the trainings")
        taking[name].add_argument("--hours", type=float, help="in place of most_hours")
    taking["send"].add_argument("--card", choices=CARDS, help="in place of the settings file's")
    taking["send"].add_argument("--show", action="store_true", help="only show what would start")
    taking["compare"].add_argument("--cards", nargs="+", choices=CARDS, required=True)
    taking["fetch"].add_argument(
        "--every", type=float, metavar="SECONDS", help="go on until all are through"
    )
    taking["fetch"].add_argument("--into", type=Path, default=MACHINES, metavar="FOLDER")
    taking["stop"].add_argument("names", nargs="+", metavar="NAME")
    args = parser.parse_args()
    try:
        site = ModalSite.read(args.site)
        if args.action == "send":
            site = site.but(args.card, args.hours)
            if args.show:
                show(site, batch.read(args.batch))
            else:
                start(ModalFar(site), batch.read(args.batch), Code.here())
        elif args.action == "compare":
            compare(site.but(None, args.hours), args.batch, args.cards)
        elif args.action == "stop":
            stop(ModalFar(site), args.names)
        else:
            if args.every is not None and args.every < LEAST_EVERY_S:
                raise RefusedError(f"--every has to be at least {LEAST_EVERY_S:.0f} seconds")
            keep_fetching(ModalFar(site), args.into, args.every)
    except (RefusedError, UnreachableError) as error:
        sys.exit(f"air65 modal: {error}")
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
