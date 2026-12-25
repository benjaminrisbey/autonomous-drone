"""A batch from here to a cluster and back, with a stand-in for all that is not ours: ssh that stays
on this machine, Slurm, and a training that needs no graphics card."""

import json
import signal
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from air65.clusters import batch, cluster, fetch
from air65.clusters.far import Far, UnreachableError
from air65.clusters.record import (
    FAILED,
    FINISHED,
    GONE,
    RUNNING,
    RUNS,
    STOPPED,
    WAITING,
    Record,
)
from air65.clusters.send import Code, plan, send
from air65.clusters.site import RefusedError

pytestmark = pytest.mark.usefixtures("slurm")


@pytest.fixture
def there(tmp_path):
    """The cluster's own folder for runs."""
    return tmp_path / "scratch" / "air65" / RUNS


@pytest.fixture
def here(tmp_path):
    return tmp_path / "machines" / "test-cluster"


@pytest.fixture
def sent(far, code, tmp_path):
    """Sends a batch of trainings with these settings of their own, each under its name."""

    def go(updates: int = 3, **runs: dict[str, Any]) -> list[str]:
        shared = {"circuits": ["track1"], "updates": updates}
        lines = ['program = "train-circuit"']
        for name, own in runs.items():
            options = shared | own
            lines += ["[[runs]]", f'name = "{name}"']
            lines += [f"{option} = {json.dumps(value)}" for option, value in options.items()]
        path = tmp_path / "try.toml"
        path.write_text("\n".join(lines), encoding="utf-8")
        done = send(far, far.folder(), path.stem, batch.read(path), code)
        return [record.name for record in done.start]

    return go


@pytest.fixture
def states(far, tmp_path):
    def now() -> dict[str, str]:
        seen = fetch.fetch(far, far.folder(), tmp_path / "machines")
        return {name: seen.state(name)[0] for name in seen.records}

    return now


def record(there, name: str) -> Record:
    return Record.read((there / f"{name}.job").read_text(encoding="utf-8"))


def begun(log) -> None:
    """Waits until a training has printed that it learned something."""
    end = time.monotonic() + 30
    while not log.exists() or " update " not in log.read_text(encoding="utf-8"):
        assert time.monotonic() < end, "the training has not begun"
        time.sleep(0.02)


def test_a_batch_runs_there_and_comes_back(sent, states, slurm, here, tmp_path):
    (tmp_path / "told.pt").write_text("an older pilot", encoding="utf-8")
    names = sent(a={"seed": 1}, b={"carry-on": str(tmp_path / "told.pt")})
    assert names == ["try-a", "try-b"]
    assert states() == {"try-a": WAITING, "try-b": WAITING}
    slurm.work()
    assert states() == {"try-a": FINISHED, "try-b": FINISHED}
    log = (here / "try-b.log").read_text(encoding="utf-8")
    assert log.startswith("from an older pilot\n") and log.endswith("tested\n")
    assert json.loads((here / "try-a.pt").read_text())["updates"] == 3
    assert {path.name for path in here.iterdir()} == {
        "machine.json",
        *(f"{name}{kind}" for name in names for kind in (".card", ".log", ".pt", ".progress")),
    }
    assert (here / "try-a.card").read_text().startswith("97, 14000, ")
    told = json.loads((here / "machine.json").read_text(encoding="utf-8"))
    assert told["name"] == "Test Cluster"
    assert told["every_s"] is None
    run = told["runs"]["try-a"]
    assert run["command"] == ["train-circuit", "--circuits", "track1", "--updates=3", "--seed=1"]
    assert (run["state"], run["tries"], run["job"]) == (FINISHED, 1, "1001_0")
    # As old as it is there, so that the dashboard can tell how long it has been silent.
    assert run["saved"] == pytest.approx((here / "try-a.pt").stat().st_mtime, abs=1e-3)


def test_a_job_whose_time_is_up_goes_on_in_the_next(sent, states, slurm, here, there):
    sent(updates=20, a={})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    assert states() == {"try-a": RUNNING}
    assert slurm.end("1001_0", first, signal.SIGUSR1) == 0
    assert states() == {"try-a": WAITING}
    learned = json.loads((there / "try-a.progress").read_text())["updates"]
    assert 0 < learned < 20
    slurm.work()
    assert states() == {"try-a": FINISHED}
    log = (here / "try-a.log").read_text(encoding="utf-8")
    assert f"update {learned}\n" in log  # it went on from there, and did not begin anew
    assert json.loads((here / "try-a.pt").read_text())["updates"] == 20
    assert record(there, "try-a").tries == 2


def test_a_training_does_not_go_on_for_ever(sent, slurm, there, far, monkeypatch):
    monkeypatch.setitem(vars(far.site), "most_starts", 1)
    sent(updates=50, a={})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    assert slurm.end("1001_0", first, signal.SIGUSR1) == 1
    assert "as many as most_starts allows" in record(there, "try-a").why
    assert record(there, "try-a").state == STOPPED
    assert slurm.queue() == {}


def test_a_cluster_that_queues_nothing_again(sent, states, slurm, there):
    (slurm.place / "never again").touch()
    sent(updates=20, a={})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    assert slurm.end("1001_0", first, signal.SIGUSR1) == 1
    assert states() == {"try-a": STOPPED}
    assert "send the batch again" in record(there, "try-a").why
    assert sent(updates=20, a={}) == ["try-a"]
    slurm.work()
    assert states() == {"try-a": FINISHED}
    assert "resuming after" in (there / "try-a.log").read_text(encoding="utf-8")


def test_what_ends_with_an_error_is_not_tried_again(sent, states, slurm, there, here):
    sent(a={"entropy": 2.0}, b={})
    slurm.work()
    assert states() == {"try-a": FAILED, "try-b": FINISHED}
    assert "its log says why" in record(there, "try-a").why
    assert "that is no training" in (here / "try-a.log").read_text(encoding="utf-8")


def test_a_batch_that_is_sent_again_starts_only_what_is_missing(sent, states, slurm, there):
    sent(updates=20, a={}, b={"updates": 1}, c={})
    first = slurm.start("1001_0")
    slurm.end("1001_1", slurm.start("1001_1"))
    begun(there / "try-a.log")
    slurm.end("1001_0", first, signal.SIGTERM)  # somebody ended it there
    assert states() == {"try-a": STOPPED, "try-b": FINISHED, "try-c": WAITING}
    again = sent(updates=20, a={}, b={"updates": 1}, c={}, d={"updates": 1})
    assert again == ["try-a", "try-d"]
    slurm.work()
    assert set(states().values()) == {FINISHED}


def test_what_the_queue_no_longer_knows_is_gone(sent, states, slurm, there):
    sent(updates=20, a={})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    slurm.end("1001_0", first, signal.SIGKILL)  # as when a machine fails
    assert states() == {"try-a": GONE}
    assert sent(updates=20, a={}) == ["try-a"]


def test_a_job_that_never_reached_its_training_says_why(sent, slurm, far, there):
    sent(a={})
    for python in there.parent.glob("envs/*/bin/python"):
        python.unlink()
    slurm.work()
    state, why = fetch.look(far).state("try-a")
    assert state == GONE
    assert "it was waiting" in why
    assert "bin/python: No such file" in why


def test_the_same_name_with_other_settings_is_refused(sent):
    sent(a={"seed": 1})
    with pytest.raises(RefusedError, match="was sent before with other settings"):
        sent(a={"seed": 2})


def test_a_training_goes_on_with_the_code_it_learned_with(sent, slurm, there, far, code, tmp_path):
    sent(updates=20, a={}, b={"entropy": 2.0})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    slurm.end("1001_0", first, signal.SIGTERM)
    slurm.work()
    wanted = batch.read(tmp_path / "try.toml")
    newer = Code("0123456789ab", b"other packages", code.root)
    seen = fetch.look(far)
    assert not (there / "try-b.progress").exists()
    a, b = plan(wanted, seen, newer.commit, newer.environment(far.site.torch)).start
    assert (a.code, b.code) == (code.commit, newer.commit)
    assert (a.env, b.env) == (code.environment(far.site.torch), newer.environment(far.site.torch))


def test_some_can_be_ended(sent, states, far, capsys):
    sent(a={}, b={})
    with pytest.raises(RefusedError, match="no training called try-c"):
        cluster.stop(far, ["try-c"])
    cluster.stop(far, ["try-a"])
    assert "Ended: try-a." in capsys.readouterr().out
    assert states() == {"try-a": GONE, "try-b": WAITING}


def test_only_what_is_in_a_commit_is_sent(code):
    (code.root / "src/air65/new.py").write_text("")
    with pytest.raises(RefusedError, match=r"commit these first(.|\n)*new\.py"):
        Code.here(code.root)
    with pytest.raises(RefusedError, match="not a checkout of its own"):
        Code.here(code.root / "src")


def test_what_fails_there_is_said_here(far, ssh, tmp_path):
    with pytest.raises(UnreachableError, match=r"Test Cluster: .*nothing-like-that"):
        far.run("nothing-like-that\necho never")
    (ssh / "squeue").unlink()
    with pytest.raises(UnreachableError, match="squeue"):
        fetch.fetch(far, far.folder(), tmp_path / "machines")
    assert not (tmp_path / "machines").exists()


def test_a_program_that_this_computer_does_not_have(far, monkeypatch):
    monkeypatch.setenv("PATH", "/nowhere")
    with pytest.raises(RefusedError, match="this needs ssh"):
        far.folder()


def test_what_a_login_prints_is_no_answer(far, tmp_path):
    (tmp_path / "home" / ".bash_profile").write_text("echo Welcome to the cluster\n")
    assert far.run("echo yes; cat") == "yes\n"  # and nothing there can wait for an answer
    assert far.folder() == str(tmp_path / "scratch" / "air65")


def test_the_command_shows_what_it_would_send(tmp_path, monkeypatch, capsys):
    site, runs = tmp_path / "my-x.toml", tmp_path / "try.toml"
    site.write_text('name = "X"\nssh = "x"\nfolder = "$HOME/a"\njob = { time = "1:00" }')
    runs.write_text('program = "train-circuit"\nseeds = [1, 2]')
    monkeypatch.setattr(sys, "argv", ["air65", "send", str(site), str(runs), "--show"])
    monkeypatch.setattr(Far, "run", None)  # nothing is asked of the cluster
    cluster.main()
    said = capsys.readouterr().out
    assert "try-s2\n  air65 train-circuit --seed=2\n" in said
    assert "#SBATCH --array=0-1%4" in said


def test_the_command_says_what_is_wrong_and_no_more(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["air65", "fetch", str(tmp_path / "none.toml")])
    with pytest.raises(SystemExit, match=r"air65 cluster: .*none\.toml can't be read"):
        cluster.main()


def test_fetching_goes_on_when_the_cluster_is_away_for_a_while(
    sent, slurm, far, ssh, monkeypatch, tmp_path, capsys
):
    sent(a={})
    turns = iter(["away", "back", "end"])

    def sleep(_: float) -> None:
        turn = next(turns)
        if turn == "end":
            raise KeyboardInterrupt
        if turn == "away":
            (ssh / "squeue").rename(ssh / "nothing")
        else:
            (ssh / "nothing").rename(ssh / "squeue")
            slurm.work()

    clock = SimpleNamespace(sleep=sleep, strftime=time.strftime)
    monkeypatch.setattr(cluster, "time", clock)
    with pytest.raises(KeyboardInterrupt):
        cluster.keep_fetching(far, tmp_path / "machines", 60.0)
    said, wrong = capsys.readouterr()
    assert "1 waiting. They are in" in said
    assert "try-a: finished" in said
    assert "Test Cluster: " in wrong
    assert far.unattended
