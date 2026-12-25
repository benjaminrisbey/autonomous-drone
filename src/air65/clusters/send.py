"""Sends a batch of trainings to a cluster: this commit's code, the packages it needs, the files
that trainings start from, and a job for each training.

Sending the same batch again starts whatever is not through, not running and not waiting. So that is
also how to go on with what was stopped, and how to add runs to a batch.
"""

import hashlib
import io
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .batch import Wanted
from .far import Far, found
from .fetch import Seen, look
from .record import FINISHED, RUNNING, RUNS, WAITING, Record
from .site import RefusedError, Site
from .slurm import LIST, SCRIPT, SENT, script, submit

ROOT = Path(__file__).resolve().parents[3]  # the checkout that this program runs from
VERSIONS = "versions"  # the folder there with a folder for each commit that was sent
CODE = ("src", "policies", "pyproject.toml", "uv.lock", ".python-version")  # what trainings need
UV = "0.14.0"
MARK = 12  # characters of a fingerprint: enough to tell them apart


@dataclass(frozen=True)
class Code:
    """The commit that trainings run, and the list of packages that belongs to it."""

    commit: str
    lock: bytes
    root: Path = ROOT

    @classmethod
    def here(cls, root: Path = ROOT) -> "Code":
        """This checkout's. Refuses one with changes that are in no commit: they would not be sent,
        and nobody could say later what a pilot was trained with."""
        top = _git(root, "rev-parse", "--show-toplevel").decode().strip()
        if Path(top).resolve() != root.resolve():
            raise RefusedError(f"{root} is not a checkout of its own, so its commit can't be told")
        if changed := _git(root, "status", "--porcelain", "--", *CODE).decode().rstrip():
            raise RefusedError(
                f"commit these first, since only what is in a commit is sent:\n{changed}"
            )
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        return cls(commit[:MARK], _git(root, "show", f"{commit}:uv.lock"), root)

    def environment(self, torch: str = "") -> str:
        """A name for the packages it needs there. Commits that need the same share them. `torch`
        is a site's own version of it."""
        return hashlib.sha256(self.lock + torch.encode()).hexdigest()[:MARK]

    def unpack(self, folder: Path) -> None:
        packed = _git(self.root, "archive", "--format=tar", self.commit, "--", *CODE)
        with tarfile.open(fileobj=io.BytesIO(packed)) as files:
            files.extractall(folder, filter="data")

    def installing(self, site: Site) -> str:
        """Lines of bash that install its packages in the cluster's folder, with a Python of their
        own. That needs no administrator, and it is done once for each list of packages."""
        env = f"envs/{self.environment(site.torch)}"
        project = f"{VERSIONS}/{self.commit}"
        if own := site.own_torch:
            version, cuda = own
            install = f"""bin/uv venv --clear --python "$(cat {project}/.python-version)" {env}
    bin/uv pip install --python {env}/bin/python --torch-backend {cuda} \\
        "torch=={version}" --requirements {project}/pyproject.toml"""
        else:
            install = f"""UV_PROJECT_ENVIRONMENT="$PWD/{env}" bin/uv sync --project {project} \\
        --locked --no-dev --no-install-project"""
        return f"""
export UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/python"
export UV_PYTHON_PREFERENCE=only-managed
if ! [ -x bin/uv ]; then
    curl -LsSf https://astral.sh/uv/{UV}/install.sh > uv-install.sh
    UV_UNMANAGED_INSTALL="$PWD/bin" sh uv-install.sh >&2
    rm uv-install.sh
fi
if ! [ -e {env}/ready ]; then
    {install}
    touch {env}/ready
fi
"""


def _git(root: Path, *asked: str) -> bytes:
    done = subprocess.run([found("git"), "-C", root, *asked], capture_output=True, check=False)
    if done.returncode:
        raise RefusedError(f"git {asked[0]}: {done.stderr.decode().strip()}")
    return done.stdout


@dataclass(frozen=True)
class Plan:
    """What sending a batch comes to, once it is known what is there already."""

    start: list[Record]  # these go into the queue
    leave: dict[str, str]  # and these don't, with the state that each is in


def plan(wanted: Sequence[Wanted], seen: Seen, commit: str, env: str) -> Plan:
    start: list[Record] = []
    leave: dict[str, str] = {}
    for each in wanted:
        command, code = list(each.command), (commit, env)
        if before := seen.records.get(each.name):
            if before.command != command:
                raise RefusedError(
                    f"{each.name} was sent before with other settings. Give the batch or the run "
                    f"another name.\n  then: {' '.join(before.command)}\n"
                    f"  now:  {' '.join(command)}"
                )
            state, _ = seen.state(each.name)
            if state in (WAITING, RUNNING, FINISHED):
                leave[each.name] = state
                continue
            if f"{each.name}.progress" in seen.files:
                # It has learned something, so it goes on with the code that it learned with.
                code = before.code, before.env
        start.append(Record(each.name, command, *code, asked=seen.now))
    return Plan(start, leave)


def send(far: Far, folder: str, name: str, wanted: Sequence[Wanted], code: Code) -> Plan:
    """Puts what is not through yet of these trainings in the queue. `name` is the batch's, and
    `folder` the site's in full."""
    doing = plan(wanted, look(far), code.commit, code.environment(far.site.torch))
    if not doing.start:
        return doing
    with tempfile.TemporaryDirectory(prefix="air65-") as made:
        code.unpack(Path(made) / VERSIONS / code.commit)
        far.send(Path(made), folder)
    far.run(code.installing(far.site), heard=True)
    # Only now, so that nothing speaks of trainings that could not have started.
    sent = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    with tempfile.TemporaryDirectory(prefix="air65-") as made:
        pack(Path(made), doing.start, wanted)
        place = Path(made) / SENT / sent
        place.mkdir(parents=True)
        lines = (f"{record.name} {record.code} {record.env}\n" for record in doing.start)
        (place / LIST).write_text("".join(lines), encoding="utf-8")
        job = script(far.site, folder, sent, len(doing.start))
        (place / SCRIPT).write_text(job, encoding="utf-8")
        far.send(Path(made), folder)
    far.run(submit(sent))
    return doing


def pack(to: Path, start: list[Record], wanted: Sequence[Wanted]) -> None:
    """The records of some trainings and the files they start from, laid out as they are there."""
    names = {record.name for record in start}
    for given in {given for each in wanted if each.name in names for given in each.given}:
        place = to / given.folder
        place.mkdir(parents=True, exist_ok=True)
        for file in given.files:
            shutil.copy2(file, place / file.name)
    for record in start:
        record.save(to / RUNS)
