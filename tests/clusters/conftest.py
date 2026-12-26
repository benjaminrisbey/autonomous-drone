"""A cluster that is only a folder of this machine, reached by an ssh that goes nowhere, and a small
checkout to send there whose training needs no graphics card."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import air65
from air65.clusters.far import Far
from air65.clusters.send import Code
from air65.clusters.site import Site
from clusters import stand_in_slurm

HERE = Path(__file__).parent
# Leaves out the options and the name of the machine, and runs the rest here.
SSH = """#!/bin/bash
while [[ $1 == -* ]]; do [[ $1 == -o ]] && shift; shift; done
shift
exec bash -c "$*"
"""
# Says once how busy a card is, and then waits, as the real one does with -l.
CARD = "#!/bin/bash\necho 97, 14000, 40960, 61, 250.3, A Card\nexec sleep 60\n"
SENT = (
    "__init__.py",
    "__main__.py",
    "cli.py",
    "paths.py",
    "version.py",
    "clusters",
)  # of the package, to that cluster


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def ssh(tmp_path, monkeypatch) -> Path:
    """The folder with this machine's stand-in for ssh, which comes first in PATH."""
    programs = tmp_path / "programs"
    program(programs / "ssh", SSH)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))  # whoever runs the tests may have a profile
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    return programs


@pytest.fixture
def site(tmp_path) -> Site:
    folder = tmp_path / "scratch" / "air65"
    return Site("Test Cluster", "somewhere", str(folder), {"time": "00:02:00"}, at_once=2)


@pytest.fixture
def far(ssh, site) -> Far:
    assert (ssh / "ssh").exists()  # nothing here may reach another machine
    return Far(site)


@pytest.fixture
def code(tmp_path, monkeypatch) -> Code:
    """The one commit of a small checkout, and in place of the packages it needs, those here."""
    root = tmp_path / "checkout"
    package = Path(air65.__file__).parent
    for name in SENT:
        copy = shutil.copytree if (package / name).is_dir() else shutil.copy
        (root / "src/air65").mkdir(parents=True, exist_ok=True)
        copy(package / name, root / "src/air65" / name)
    (root / "src/air65/training").mkdir()
    (root / "src/air65/training/__init__.py").write_text("")
    shutil.copy(HERE / "stand_in_training.py", root / "src/air65/training/train_circuit.py")
    (root / "policies").mkdir()
    for name in ("policies/a.pt", "pyproject.toml", "uv.lock", ".python-version"):
        (root / name).write_text("for the test\n")
    (root / ".gitignore").write_text("__pycache__/\n")
    who = ("-c", "user.name=A Test", "-c", "user.email=test@example.com")
    for asked in (("init", "-q"), ("add", "."), (*who, "commit", "-q", "-m", "All")):
        subprocess.run(["git", "-C", root, *asked], check=True)

    def installing(self: Code, site: Site) -> str:
        env = f"envs/{self.environment(site.torch)}"
        return f"""mkdir -p {env}/bin
printf '#!/bin/bash\\nexec "{sys.executable}" "$@"\\n' > {env}/bin/python
chmod +x {env}/bin/python"""

    monkeypatch.setattr(Code, "installing", installing)
    return Code.here(root)


class Slurm:
    """The stand-in for Slurm, and the machine that its jobs run on."""

    def __init__(self, place: Path):
        self.place = place

    def queue(self) -> dict[str, Any]:
        return stand_in_slurm.read(self.place)

    def _now(self, name: str, state: str | None) -> None:
        jobs = self.queue()
        if state:
            jobs[name]["state"] = state
        else:
            jobs.pop(name, None)
        stand_in_slurm.write(self.place, jobs)

    def start(self, name: str) -> subprocess.Popen[bytes]:
        """Starts a job that waits."""
        job = self.queue()[name]
        self._now(name, "RUNNING")
        together, _, task = name.partition("_")
        ours = {"SLURM_ARRAY_JOB_ID": together, "SLURM_ARRAY_TASK_ID": task}
        with Path(job["output"]).open("ab") as said:
            return subprocess.Popen(
                ["bash", "-l", job["script"]],
                cwd=job["folder"],
                env=os.environ | ours,
                stdout=said,
                stderr=said,
            )

    def end(
        self, name: str, running: subprocess.Popen[bytes], told: signal.Signals | None = None
    ) -> int:
        """Waits for a job to end, or ends it with this signal."""
        if told:
            running.send_signal(told)
        code = running.wait(timeout=60)
        if self.queue().get(name, {}).get("state") == "RUNNING":
            self._now(name, None)
        return code

    def work(self) -> None:
        """Runs every job that waits, one after the other, to its end."""
        for name, job in self.queue().items():
            if job["state"] == "PENDING":
                self.end(name, self.start(name))


@pytest.fixture
def slurm(ssh, tmp_path, monkeypatch) -> Slurm:
    place = tmp_path / "slurm"
    place.mkdir()
    monkeypatch.setenv("STAND_IN_SLURM", str(place))
    text = f"#!{sys.executable}\n" + (HERE / "stand_in_slurm.py").read_text(encoding="utf-8")
    for name in ("sbatch", "squeue", "scontrol", "scancel"):
        program(ssh / name, text)
    program(ssh / "nvidia-smi", CARD)
    return Slurm(place)
