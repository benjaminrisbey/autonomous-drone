"""What Slurm is asked, and what its answers mean."""

import subprocess

import pytest

from air65.clusters import slurm
from air65.clusters.site import Site
from air65.clusters.slurm import Queued


def test_a_job_asks_for_what_the_site_says_and_what_this_needs():
    job = {"time": "04:00:00", "gres": "gpu:a100:1", "exclusive": True, "oversubscribe": False}
    site = Site("N", "n", "/x", job, before=("module load a",), at_once=3, warn_s=90)
    text = slurm.script(site, "/scratch/me", "b-1", 6)
    asked = [line.removeprefix("#SBATCH --") for line in text.splitlines() if "#SBATCH" in line]
    assert asked[:3] == ["time=04:00:00", "gres=gpu:a100:1", "exclusive"]
    assert {"array=0-5%3", "requeue", "signal=B:USR1@90", "chdir=/scratch/me"} <= set(asked)
    assert "output=/scratch/me/sent/b-1/%a.out" in asked
    # Slurm reads no more of its lines after the first command.
    assert text.index("module load a") > text.rindex("#SBATCH")
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


@pytest.mark.parametrize(
    ("told", "seconds"),
    [("2-03:04:05", 183845), ("3:04:05", 11045), ("4:05", 245), ("0:00", 0), ("UNLIMITED", None)],
)
def test_time_left(told, seconds):
    assert slurm.left_s(told) == seconds


def test_lines_of_the_queue():
    runs = slurm.queued("12_3|RUNNING|1:00:00|gpu03|None|air65-b-1")
    assert runs == Queued("12_3", True, 3600.0, "gpu03", place="b-1/3")
    waits = slurm.queued("12_4|PENDING|4:00:00||Resources|air65-b-1")
    assert waits == Queued("12_4", False, why="no graphics card is free", place="b-1/4")
    assert slurm.queued("12_4|PENDING|4:00||(ReqNodeNotAvail)|air65-b").why == "(ReqNodeNotAvail)"
    assert slurm.queued("99_1|RUNNING|1:00|gpu03|None|a job | of another program").place is None
