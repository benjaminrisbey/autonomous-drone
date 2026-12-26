"""The same way to a cluster and back, with real Slurm, where start_slurm.sh has started it.
GitHub's workflow `cluster.yml` does that."""

import json
import shutil
import subprocess
import time
from dataclasses import replace

import pytest

from air65.clusters import batch, cluster
from air65.clusters.far import Far
from air65.clusters.fetch import Seen, fetch
from air65.clusters.record import FINISHED, OVER, RUNNING, RUNS, STOPPED, WAITING
from air65.clusters.send import Code, send
from air65.clusters.site import Site
from shared import ROOT

pytestmark = pytest.mark.skipif(not shutil.which("sbatch"), reason="needs Slurm")

ON_THE_PROCESSOR = ROOT / "tests" / "clusters" / "on_the_processor"


@pytest.fixture
def real(ssh) -> Far:
    """That cluster. Its jobs may take three minutes, and are told a minute or two before."""
    assert (ssh / "ssh").exists()
    job = {"time": "00:03:00", "gres": "gpu:1", "cpus-per-task": 1}
    folder = "$HOME/scratch/air65"  # which its own shell has to fill in
    return Far(Site("Real", "somewhere", folder, job, at_once=2, warn_s=60))


def fetched(far: Far, tmp_path, patience_s: float) -> tuple[Seen, set[str]]:
    """Fetches until every training is over. Returns the last look, and every state there was."""
    folder, states, end = far.folder(), set(), time.monotonic() + patience_s
    while True:
        seen = fetch(far, folder, tmp_path / "machines", 60.0)
        now = [seen.state(name)[0] for name in seen.records]
        states |= set(now)
        if all(state in OVER for state in now):
            return seen, states
        assert time.monotonic() < end, f"still {now} after {patience_s:.0f} s\n{told(far, seen)}"
        time.sleep(2)


def told(far: Far, seen: Seen) -> str:
    """What the cluster knows of its trainings, and the last that each of them wrote."""
    records = "\n".join(str(record) for record in seen.records.values())
    return f"{records}\n{far.run(f'cd {far.folder()}/{RUNS} && tail -n 15 *.log')}"


def test_a_job_that_runs_out_of_time_goes_on_in_the_next(real, code, tmp_path):
    path = tmp_path / "long.toml"
    path.write_text('program = "train-circuit"\noptions = { updates = 1600 }')  # about 170 s
    send(real, real.folder(), "long", batch.read(path), code)
    seen, states = fetched(real, tmp_path, 900)
    record = seen.records["long"]
    assert (record.state, record.tries) == (FINISHED, 2), record
    assert {WAITING, RUNNING, FINISHED} <= states
    here = tmp_path / "machines" / "real"
    assert json.loads((here / "long.pt").read_text(encoding="utf-8"))["updates"] == 1600
    assert (here / "long.log").read_text(encoding="utf-8").count("resuming after") == 1


def test_real_trainings_with_all_that_they_need(real, tmp_path, monkeypatch):
    """This checkout's own code, installed there from nothing, and trainings of a few updates."""
    # Four processors for two trainings take minutes, and a job that is ended starts its test over.
    real = Far(replace(real.site, job=real.site.job | {"time": "00:20:00"}))
    path = tmp_path / "short.toml"
    path.write_text(
        'program = "train-circuit"\nseeds = [1, 2]\n'
        f'options = {{ drones = 32, updates = 4, carry-on = "{ROOT / "policies/pipes.pt"}" }}'
    )
    usual = Code.installing

    def installing(self: Code, site: Site) -> str:
        there = f"envs/{self.environment(site.torch)}/lib/python3*/site-packages"
        return f"{usual(self, site)}cp {ON_THE_PROCESSOR}/* {there}\n"

    monkeypatch.setattr(Code, "installing", installing)
    folder = real.folder()
    cache = subprocess.run(["uv", "cache", "dir"], capture_output=True, text=True, check=True)
    real.run(f"mkdir -p cache\nln -s '{cache.stdout.strip()}' cache/uv")  # torch is large
    send(real, folder, "short", batch.read(path), Code.here())
    seen, _ = fetched(real, tmp_path, 900)
    print(told(real, seen))
    here = tmp_path / "machines" / "real"
    for name in ("short-s1", "short-s2"):
        log = (here / f"{name}.log").read_text(encoding="utf-8")
        assert seen.records[name].state == FINISHED, log
        assert "of 1000 flew 10 clean laps" in log
        assert (here / f"{name}.progress").stat().st_size > 1e6
        assert '"kind": "start"' in (here / f"{name}.journal").read_text(encoding="utf-8")


def test_a_training_can_be_ended(real, code, tmp_path, capsys):
    path = tmp_path / "ended.toml"
    path.write_text('program = "train-circuit"\nseeds = [1, 2, 3]\noptions = { updates = 1000 }')
    folder = real.folder()
    send(real, folder, "ended", batch.read(path), code)
    end = time.monotonic() + 120
    while not (real_runs := tmp_path / "home/scratch/air65" / RUNS / "ended-s1.log").exists():
        assert time.monotonic() < end, "the first training has not begun"
        time.sleep(1)
    assert real_runs.exists()
    cluster.about(real)
    assert "main*|" in capsys.readouterr().out.replace("  ", "|").replace(" ", "")
    cluster.stop(real, ["ended-s1", "ended-s2", "ended-s3"])
    time.sleep(15)
    seen = fetch(real, folder, tmp_path / "machines")
    assert seen.queue == {}
    assert seen.state("ended-s1")[0] == STOPPED
