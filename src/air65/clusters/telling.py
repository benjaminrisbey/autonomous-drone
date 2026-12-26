"""Sends what a training has written to the site on the internet, from the machine that it runs on.
So it can be watched there also while the computer at home, which fetches everything, is off.

Where to is told by environment variables that only such a machine has. On Modal they are a secret
of the account: "On Modal" in the README says how it is made. Its key can write into one folder of
the site's server and do nothing else.
"""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Generator, MutableMapping
from dataclasses import dataclass
from pathlib import Path

from air65.paths import write_whole

from .fetch import GROWING, SAVED, STATE, File, Seen
from .record import ENDING, OVER, RUNNING, Record
from .slurm import Queued

EVERY_S = 120.0
PATIENCE_S = 100.0  # for one time of sending
LAST_S = 20.0  # and for the last, as a machine that is taken away has only half a minute
# Where the site lets files in, as rsync names it, the private key for that, and the line that
# ~/.ssh/known_hosts would have for the site's server.
TO, KEY, HOST = "AIR65_SITE_TO", "AIR65_SITE_KEY", "AIR65_SITE_HOST"
PLACE = "AIR65_SITE_PLACE"  # what the site calls the machine that the training is on


@dataclass(frozen=True)
class Telling:
    """One training, and where the site lets its files in."""

    name: str
    runs: Path
    to: str
    key: str
    host: str
    place: str

    @classmethod
    def of(cls, name: str, runs: Path, told: MutableMapping[str, str]) -> "Telling | None":
        """As the environment tells it, or None if it doesn't. What it told is taken out of it, so
        that the training itself never sees the key."""
        to, key, host, place = (told.pop(each, "") for each in (TO, KEY, HOST, PLACE))
        return cls(name, runs, to, key, host, place) if to and key and host and place else None

    @contextlib.contextmanager
    def going_on(self) -> Generator[None]:
        """Sends what is new every two minutes, and once more at the end. A site that can't be
        reached never holds the training up."""
        over = threading.Event()

        def keep_on() -> None:
            settled = False  # whether the site has the file that says how it was started
            while True:
                settled |= self._try(PATIENCE_S, saved=not settled)
                if over.wait(EVERY_S):
                    return

        going = threading.Thread(target=keep_on, name="telling", daemon=True)
        going.start()
        try:
            yield
        finally:
            over.set()
            going.join(LAST_S / 2)  # or what it still sends would come after the last word
            self._try(LAST_S, saved=True)

    def _try(self, most_s: float, *, saved: bool) -> bool:
        try:
            return self.send(most_s, saved=saved)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            said = getattr(error, "stderr", None) or str(error)
            print(f"the site can't be told: {said.strip()}", file=sys.stderr, flush=True)
            return False

    def send(self, most_s: float, *, saved: bool) -> bool:
        """Sends what is new. The pilot, and what a training goes on from, are rewritten every few
        seconds and are large: `saved` says whether they are sent too. True if both were."""
        with tempfile.TemporaryDirectory(prefix="air65-site-") as made:
            key, host, out = (Path(made) / name for name in ("key", "host", "out"))
            key.touch(mode=0o600)
            key.write_text(self.key.strip() + "\n", encoding="utf-8")
            host.write_text(self.host.strip() + "\n", encoding="utf-8")
            both = self.lay_out(out / self.name, saved=saved)
            ssh = f"ssh -i {key} -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
            ssh += f" -o StrictHostKeyChecking=yes -o UserKnownHostsFile={host}"
            how = ["-rtLz", "--omit-dir-times", "--chmod=D755,F644", "-e", ssh]
            subprocess.run(
                ["rsync", *how, f"{out}/", self.to],
                capture_output=True,
                text=True,
                timeout=most_s,
                check=True,
            )
        return both

    def lay_out(self, folder: Path, *, saved: bool) -> bool:
        """Lays out in this folder what is to lie on the server: links to the training's files, and
        machine.json, as a computer that fetches them would write it. True if all that a training
        saves is there."""
        folder.mkdir(parents=True)
        files = dict[str, File]()
        for ending in (*GROWING, *SAVED):
            path = self.runs / f"{self.name}{ending}"
            with contextlib.suppress(FileNotFoundError):
                told = path.stat()
                files[path.name] = File(told.st_mtime, told.st_size)
                if saved or ending in GROWING:
                    (folder / path.name).symlink_to(path.resolve())
        text = (self.runs / f"{self.name}{ENDING}").read_text(encoding="utf-8")
        record = Record.read(text)
        seen = Seen(time.time(), records={self.name: record}, files=files)
        if record.state == RUNNING:
            seen.queue[self.name] = Queued(record.job or "", going=True, node=record.node)
        # Of one that is over no more is to come, so that nobody waits for it.
        every_s = None if record.state in OVER else EVERY_S
        told = seen.told(self.place, every_s) | {"itself": True}
        write_whole(json.dumps(told, indent=1) + "\n", folder / STATE)
        return all((folder / f"{self.name}{ending}").exists() for ending in SAVED)


def telling(name: str, runs: Path) -> contextlib.AbstractContextManager[None]:
    """Tells the site of this training for as long as this lasts, if there is one to tell."""
    there = Telling.of(name, runs, os.environ)
    return there.going_on() if there else contextlib.nullcontext()
