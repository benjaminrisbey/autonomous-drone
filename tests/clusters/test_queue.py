"""The queue on a computer of one's own, as training-queue/install.sh has set it up. AIR65_QUEUE
names the private key of a computer that may send there. GitHub's workflow `cluster.yml` does that."""

import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from air65.clusters import batch
from air65.clusters.far import Far, UnreachableError
from air65.clusters.fetch import Seen, fetch, look
from air65.clusters.record import FINISHED, RUNNING, WAITING
from air65.clusters.send import send
from air65.clusters.site import Site
from shared import ROOT

KEY = os.environ.get("AIR65_QUEUE", "")
pytestmark = pytest.mark.skipif(not KEY, reason="needs the queue")


@pytest.fixture
def far() -> Far:
    """The queue, by the settings that a computer takes for it, with a folder for each test."""
    site = Site.read(ROOT / "training-queue" / "queue.example.toml")
    return Far(replace(site, folder=f"$HOME/queue-{time.time_ns()}"))


def until(far: Far, names: dict[str, str], patience_s: float = 240) -> Seen:
    """Looks until these trainings are in these states."""
    end = time.monotonic() + patience_s
    while True:
        seen = look(far)
        now = {name: seen.state(name) for name in names}
        if {name: state for name, (state, _) in now.items()} == names:
            return seen
        assert time.monotonic() < end, f"still {now}, not {names}"
        time.sleep(1)


def systemctl(*asked: str) -> None:
    subprocess.run(["sudo", "systemctl", *asked], check=True)


def test_one_at_a_time_and_a_restart_only_interrupts(far, code, tmp_path):
    path = tmp_path / "two.toml"
    path.write_text('program = "train-circuit"\nseeds = [1, 2]\noptions = { updates = 300 }')
    folder = far.folder()
    send(far, folder, "two", batch.read(path), code)
    until(far, {"two-s1": RUNNING, "two-s2": WAITING})
    time.sleep(8)  # it has learned something by now
    systemctl("kill", "--signal=KILL", "slurmd", "slurmctld")  # with all that they started
    subprocess.run(["pkill", "-KILL", "-f", f"{Path(folder).name}|two-s1"], check=False)
    systemctl("restart", "slurmctld", "slurmd")
    until(far, {"two-s1": FINISHED, "two-s2": FINISHED}, 600)
    seen = fetch(far, folder, tmp_path / "machines")
    assert seen.records["two-s1"].tries == 2
    log = (tmp_path / "machines" / "queue" / "two-s1.log").read_text(encoding="utf-8")
    assert log.count("resuming after") == 1


def test_a_second_batch_waits_for_the_first(far, code, tmp_path):
    for name in ("first", "second"):
        path = tmp_path / f"{name}.toml"
        path.write_text('program = "train-circuit"\noptions = { updates = 150 }')
        send(far, far.folder(), name, batch.read(path), code)
    until(far, {"first": RUNNING, "second": WAITING})
    until(far, {"first": FINISHED, "second": RUNNING})


def test_nobody_gets_in_without_a_key_or_from_another_computer():
    asked = ("-p", "2222", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-F", "none")
    for how, allowed in ((("-i", KEY), True), (("-o", "PubkeyAuthentication=no"), False)):
        done = subprocess.run(["ssh", *asked, *how, "127.0.0.1", "true"], check=False)
        assert (done.returncode == 0) is allowed
    listens = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True, check=True).stdout
    ours = [line.split()[3] for line in listens.splitlines()]
    ours = [each for each in ours if each.rpartition(":")[2] in ("2222", "6817", "6818")]
    assert len(ours) == 3
    assert all(each.startswith("127.0.0.1:") for each in ours), ours


def test_a_computer_without_the_queue_says_so(far):
    with pytest.raises(UnreachableError):
        Far(replace(far.site, ssh="nobody.invalid")).folder()
