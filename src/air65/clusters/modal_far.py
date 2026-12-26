"""All that is asked of Modal, through its own library: a disk there that keeps what trainings
need and write, laid out as the folder on a cluster is, and a function that runs one training.

Each kind of card has an app of its own there. Modal charges by the second for a function that
runs, and nothing for an app that only waits. Who we are, the library reads from the home folder.
"""

import contextlib
import os
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any

import modal

from .far import UnreachableError
from .fetch import File, Seen
from .modal_site import ModalSite
from .record import ENDING, RUNNING, RUNS, Record
from .send import ROOT, UV, Code
from .slurm import Queued
from .telling import PLACE

DISK = "air65"  # what Modal calls the disk
MOUNTED = "/air65"  # where a training finds it
CALLS = "calls"  # the folder there with what Modal calls each training that was started
STARTS_S = 600  # for a machine to be found and to load the packages
TRIES, TRY_AGAIN_S = 4, 2.0  # to read a record
SPARE_S = 600  # after a training's own time is up, before Modal ends it


@contextlib.contextmanager
def _said() -> Generator[None]:
    """What goes wrong there, in a line."""
    try:
        yield
    except modal.exception.AuthError as error:
        raise UnreachableError(
            f"Modal does not know this computer. Log in with `uv run modal setup` ({error})"
        ) from error
    except (modal.exception.Error, OSError) as error:
        raise UnreachableError(f"Modal: {error or type(error).__name__}") from error


def app_for(site: ModalSite, project: Path, python: str, disk: modal.Volume) -> modal.App:
    """The app that trains on this site's card, with the packages that `project` has locked."""
    app = modal.App(f"air65-{site.card.lower()}")
    bare = modal.Image.debian_slim(python_version=python)
    if site.tells:
        bare = bare.apt_install("rsync", "openssh-client")
    place = {PLACE: site.name} if site.tells else {}
    image = bare.uv_sync(str(project), extra_options="--no-dev", uv_version=UV)

    # It is sent as it stands here, so it uses nothing from around it. The code of the training is
    # on the disk, in a folder for each commit.
    @app.function(
        name="train",
        serialized=True,
        include_source=False,
        image=image,
        gpu=site.card,
        cpu=site.cores,
        memory=round(site.memory_gib * 1024),
        volumes={MOUNTED: disk},
        secrets=[modal.Secret.from_name(site.tells)] if site.tells else [],
        max_containers=site.at_once,
        single_use_containers=True,  # so that no card waits for work, which costs as much
        startup_timeout=STARTS_S,
        timeout=round(site.most_hours * 3600) + SPARE_S,
        # Not tried again after an error. A training whose machine Modal takes away does start
        # again: Modal calls the function anew, and the training goes on from what it has saved.
        retries=0,
    )
    def train(name: str, code: str, most_hours: float, folder: str) -> int:
        import os
        import subprocess
        import sys
        from pathlib import Path

        import modal

        source, cache = f"{folder}/versions/{code}/src", "/tmp/cache"  # noqa: S108
        line = [sys.executable, "-m", "air65", "cluster-job", name]
        line += [f"--job={modal.current_function_call_id()}", f"--most-hours={most_hours}"]
        Path(cache).mkdir(parents=True, exist_ok=True)
        # What it prints, on Modal's own page too, which can be read while this computer is off.
        log = f"{folder}/runs/{name}.log"
        shown = subprocess.Popen(["tail", "-n", "0", "-F", log], stderr=subprocess.DEVNULL)
        job = subprocess.Popen(
            line,
            cwd=folder,
            env={**os.environ, **place, "PYTHONPATH": source, "XDG_CACHE_HOME": cache},
            start_new_session=True,  # Modal's signals come to this program alone
        )
        try:
            return job.wait()
        finally:  # also when Modal takes the machine away or somebody ends the call
            job.terminate()
            job.wait()
            shown.terminate()
            shown.wait()

    return app


class ModalFar:
    """Our account on Modal."""

    def __init__(self, site: ModalSite) -> None:
        self.site = site
        self._disk = modal.Volume.from_name(DISK, create_if_missing=True, version=2)

    def send(self, folder: Path) -> None:
        """Puts all that is in this folder on the disk, over what is there."""
        with _said(), self._disk.batch_upload(force=True) as sending:
            sending.put_directory(folder, "/")

    def start(self, records: Sequence[Record], code: Code) -> None:
        """Starts these, once their records are on the disk. The packages are those of `code`."""
        python = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory(prefix="air65-") as made, _said():
            code.unpack(Path(made))
            app = app_for(self.site, Path(made), python, self._disk)
            with modal.enable_output():
                app.deploy()
        train = modal.Function.from_name(f"air65-{self.site.card.lower()}", "train")
        for record in records:
            with _said():
                call = train.spawn(record.name, record.code, self.site.most_hours, MOUNTED)
            # One by one: if the next fails, this one is known all the same.
            with tempfile.TemporaryDirectory(prefix="air65-") as made:
                (Path(made) / CALLS).mkdir()
                (Path(made) / CALLS / record.name).write_text(call.object_id, encoding="utf-8")
                self.send(Path(made))

    def look(self) -> Seen:
        """Asks what is there."""
        seen = Seen(now=time.time())
        with _said():
            for entry in self._listed(RUNS):
                name = Path(entry.path).name
                seen.files[name] = File(float(entry.mtime), entry.size)
            for name in seen.files:
                if name.endswith(ENDING):
                    record = self._record(name)
                    seen.records[record.name] = record
            calls = self.calls()
        for name, record in seen.records.items():
            if name in calls and self._going_on(calls[name]):
                # Modal doesn't say whether a call has a machine. The training itself does.
                going = record.state == RUNNING
                why = "" if going else "Modal is finding a card for it"
                seen.queue[name] = Queued(calls[name], going, node=record.card, why=why)
        return seen

    def _record(self, name: str) -> Record:
        """A training's record. While its job writes a new one, the disk may show it empty."""
        for _ in range(TRIES - 1):
            with contextlib.suppress(ValueError):
                return Record.read(self._read(f"{RUNS}/{name}"))
            time.sleep(TRY_AGAIN_S)
        try:
            return Record.read(self._read(f"{RUNS}/{name}"))
        except ValueError as error:
            raise UnreachableError(f"Modal: {name} can't be read: {error}") from error

    def calls(self) -> Mapping[str, str]:
        """What Modal calls each training that was started, by the training's name."""
        return {
            Path(entry.path).name: self._read(entry.path).strip() for entry in self._listed(CALLS)
        }

    def _listed(self, folder: str) -> list[Any]:
        try:
            return self._disk.listdir(folder)
        except (modal.exception.NotFoundError, FileNotFoundError):  # nothing was sent yet
            return []

    def _read(self, path: str) -> str:
        return b"".join(self._disk.read_file(path)).decode()

    def _going_on(self, call: str) -> bool:
        """Whether this call waits or runs."""
        try:
            modal.FunctionCall.from_id(call).get(timeout=0)
        except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError):
            return False  # both are TimeoutErrors too, but of a call that is over
        except (modal.exception.TimeoutError, TimeoutError):
            return True
        except (
            modal.exception.AuthError,
            modal.exception.ConnectionError,
            ConnectionError,
        ) as error:
            raise UnreachableError(f"Modal: {error}") from error
        except (modal.exception.Error, modal.exception.InputCancellation, OSError):
            return False  # it ended with an error, which is raised here as it was there
        return False

    def bring(self, names: Sequence[str], seen: Seen, here: Path) -> None:
        """Copies these files from the runs there, each whole or not at all, and as old as there."""
        here.mkdir(parents=True, exist_ok=True)
        for name in names:
            part = here / f"{name}.part"
            with _said(), part.open("wb") as file:
                for piece in self._disk.read_file(f"{RUNS}/{name}"):
                    file.write(piece)
            changed = seen.files[name].changed
            os.utime(part, (changed, changed))
            part.replace(here / name)

    def stop(self, calls: Sequence[str]) -> None:
        for call in calls:
            with _said():
                modal.FunctionCall.from_id(call).cancel()
