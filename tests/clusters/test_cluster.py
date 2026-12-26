"""A batch from here to a cluster and back, with a stand-in for all that is not ours: ssh that stays
on this machine, Slurm, and a training that needs no graphics card."""

import json
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import air65.clusters.far as asking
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
from clusters import stand_in_slurm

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


def program(path: Path, line: str) -> None:
    """Puts one of its own in place of a program."""
    path.write_text(f"#!/bin/bash\n{line}\n", encoding="utf-8")
    path.chmod(0o755)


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
    assert run["command"] == ["train-circuit", "--circuits", "track1", "--seed=1", "--updates=3"]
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


def test_a_training_does_not_go_on_for_ever(sent, slurm, there, far):
    far.site = replace(far.site, most_starts=1)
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


@pytest.mark.parametrize("ends", ["kill $$ $PPID; sleep 0.2", "kill -KILL $PPID"])
def test_a_job_may_be_ended_for_asking_for_the_queue(ends, sent, slurm, ssh, there):
    program(ssh / "scontrol", ends)  # Slurm ends all programs of a job that goes back
    sent(updates=50, a={})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    slurm.end("1001_0", first, signal.SIGUSR1)
    assert record(there, "try-a").state == WAITING


def test_a_training_that_is_through_is_not_started_again(sent, states, slurm, there):
    sent(a={})
    waiting = slurm.queue()
    slurm.work()
    stand_in_slurm.write(slurm.place, waiting)  # as when its machine fails while the job ends
    slurm.work()
    assert states() == {"try-a": FINISHED}
    assert record(there, "try-a").tries == 1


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
    newer = Code("0123456789ab", b"3.13", b"other packages", code.root)
    seen = fetch.look(far)
    assert not (there / "try-b.progress").exists()
    a, b = plan(wanted, seen, newer.commit, newer.environment(far.site.torch)).start
    assert (a.code, b.code) == (code.commit, newer.commit)
    assert (a.env, b.env) == (code.environment(far.site.torch), newer.environment(far.site.torch))
    today = plan(wanted, seen, newer.commit, newer.environment(far.site.torch), new_code=True)
    assert {each.code for each in today.start} == {newer.commit}


def test_a_pilot_that_learned_on_here_does_not_hold_up_its_batch(
    sent, states, slurm, there, here, tmp_path
):
    pilot = tmp_path / "told.pt"
    pilot.write_text("the pilot as it was")
    sent(updates=20, a={"carry-on": str(pilot)})
    first = slurm.start("1001_0")
    begun(there / "try-a.log")
    slurm.end("1001_0", first, signal.SIGTERM)
    pilot.write_text("the pilot of today")
    again = {"carry-on": str(pilot)}
    assert sent(updates=20, a=again, b=again) == ["try-a", "try-b"]
    slurm.work()
    assert states() == {"try-a": FINISHED, "try-b": FINISHED}
    assert (here / "try-a.log").read_text(encoding="utf-8").count("from the pilot as it was") == 2
    assert "from the pilot of today" in (here / "try-b.log").read_text(encoding="utf-8")


def test_a_file_that_changes_while_it_is_sent_goes_as_it_was(sent, far, slurm, here, monkeypatch):
    pilot, run = here.parent.parent / "told.pt", far.run
    pilot.write_text("the pilot as it was")

    def meanwhile(lines: str, heard: bool = False) -> str:
        if heard:  # it installs, which takes minutes
            pilot.write_text("the pilot, ten seconds later")
        return run(lines, heard)

    monkeypatch.setattr(far, "run", meanwhile)
    sent(a={"carry-on": str(pilot)})
    slurm.work()
    fetch.fetch(far, far.folder(), here.parent)
    assert "from the pilot as it was" in (here / "try-a.log").read_text(encoding="utf-8")


def test_two_who_send_at_the_same_time_start_it_once(sent, far, slurm, monkeypatch):
    run, others = far.run, iter(["another one"])

    def meanwhile(lines: str, heard: bool = False) -> str:
        if heard and next(others, None):  # it installs, which takes minutes
            assert sent(a={}) == ["try-a"]
        return run(lines, heard)

    monkeypatch.setattr(far, "run", meanwhile)
    assert sent(a={}) == []
    assert [*slurm.queue()] == ["1001_0"]


def test_no_more_run_at_once_than_the_site_says(sent, slurm):
    def asked(job: str) -> str:
        return Path(slurm.queue()[job]["script"]).read_text(encoding="utf-8")

    runs: dict[str, Any] = {"a": {}, "b": {}, "c": {}}
    sent(**runs)
    assert "--array=0-2%2\n" in asked("1001_0")
    assert "--dependency" not in asked("1001_0")
    sent(**runs, d={})  # as many as may are there already
    assert "--dependency=afterany:1001\n" in asked("1002_0")
    for job in ("1001_0", "1001_1", "1001_2"):
        slurm.end(job, slurm.start(job))
    sent(**runs, d={}, e={}, f={})
    assert "--array=0-1%1\n" in asked("1003_0")


def test_some_can_be_ended(sent, states, far, capsys):
    sent(a={}, b={})
    with pytest.raises(RefusedError, match="no training called try-c"):
        cluster.stop(far, ["try-c"])
    cluster.stop(far, ["try-a"])
    assert "Ended: try-a." in capsys.readouterr().out
    assert states() == {"try-a": STOPPED, "try-b": WAITING}
    cluster.stop(far, ["try-a"])
    assert "None of them is running or waiting." in capsys.readouterr().out


def test_a_batch_that_the_cluster_refuses_can_be_mended(sent, states, slurm, ssh, there):
    (ssh / "sbatch").rename(ssh / "kept")
    program(ssh / "sbatch", "echo Invalid account >&2; exit 1")
    with pytest.raises(UnreachableError, match="Invalid account"):
        sent(a={"seed": 1})
    assert states() == {"try-a": STOPPED}
    assert "Invalid account" in record(there, "try-a").why
    (ssh / "kept").rename(ssh / "sbatch")
    assert sent(a={"seed": 2}) == ["try-a"]
    slurm.work()
    assert states() == {"try-a": FINISHED}


def test_what_got_into_the_queue_stays_there_if_the_connection_is_lost(sent, states, ssh):
    (ssh / "sbatch").rename(ssh / "kept")
    program(ssh / "sbatch", f"cp {ssh}/kept {ssh}/copy/sbatch; {ssh}/copy/sbatch $*; exit 255")
    (ssh / "copy").mkdir()
    with pytest.raises(UnreachableError):
        sent(a={})
    assert states() == {"try-a": WAITING}
    assert sent(a={}) == []


def test_a_card_that_hangs_does_not_keep_the_job(sent, states, slurm, ssh):
    program(ssh / "nvidia-smi", "trap '' TERM; while true; do sleep 1; done")
    sent(a={})
    slurm.work()
    assert states() == {"try-a": FINISHED}


def test_what_cannot_be_read_there_stops_nothing(sent, states, there, capsys):
    sent(a={}, b={})
    (place,) = there.parent.glob("sent/*")
    (place / "0.out").write_bytes(b"caf\xe9 \r half \x0c of it\n")
    (there / "try-b.job").write_text('{"name": "try-b"}\n')
    assert states() == {"try-a": WAITING}
    assert "left out, as it can't be read" in capsys.readouterr().err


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


def test_a_file_that_does_not_arrive_is_an_error(far, ssh, tmp_path):
    program(ssh / "rsync", "echo No space left on device >&2; exit 23")
    with pytest.raises(UnreachableError, match="No space left"):
        far.bring(["try-a.pt"], "/there", tmp_path / "machines")
    program(ssh / "rsync", "exit 24")  # one was gone by the time its turn came
    far.bring(["try-a.pt"], "/there", tmp_path / "machines")


def test_what_is_not_here_yet_is_not_spoken_of(sent, states, slurm, ssh, here):
    sent(a={})
    slurm.work()
    program(ssh / "rsync", "exit 12")
    with pytest.raises(UnreachableError):
        states()
    assert not (here / "machine.json").exists()


def test_once_nobody_is_there_nothing_is_asked_and_no_wait_is_for_ever(far, ssh, monkeypatch):
    program(ssh / "ssh", f"echo $* >> {ssh}/asked; exec sleep 60")
    monkeypatch.setattr(asking, "ANSWER_S", 0.5)
    far.unattended = True
    with pytest.raises(UnreachableError, match="no answer in"):
        far.run("true")
    assert "BatchMode=yes" in (ssh / "asked").read_text()


def test_a_program_that_this_computer_does_not_have(far, monkeypatch):
    monkeypatch.setenv("PATH", "/nowhere")
    with pytest.raises(RefusedError, match="this needs ssh"):
        far.folder()


def test_what_a_login_prints_is_no_answer(far, tmp_path):
    (tmp_path / "home" / ".bash_profile").write_text("echo Welcome to the cluster\n")
    assert far.run("echo yes; cat") == "yes\n"  # and nothing there can wait for an answer
    assert far.folder() == str(tmp_path / "scratch" / "air65")
    (tmp_path / "home" / ".bash_profile").write_text("exit 0\n")
    with pytest.raises(UnreachableError, match="a login file there"):
        far.run("echo yes")


def test_what_a_logout_does_is_no_failure(far, tmp_path):
    (tmp_path / "home" / ".bash_logout").write_text("false\n")  # Ubuntu's clears the screen
    assert far.run("echo here\nexit 0\necho not here") == "here\n"
    with pytest.raises(UnreachableError):
        far.run("false\necho not here")


def test_the_command_shows_what_it_would_send(tmp_path, monkeypatch, capsys):
    site, runs = tmp_path / "my-x.toml", tmp_path / "try.toml"
    site.write_text('name = "X"\nssh = "x"\nfolder = "$HOME/a"\njob = { time = "1:00:00" }')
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


def test_nobody_asks_a_shared_machine_every_second(tmp_path, monkeypatch):
    site = tmp_path / "my-x.toml"
    site.write_text('name = "X"\nssh = "x"\nfolder = "/x"\njob = { time = "1:00:00" }')
    monkeypatch.setattr(Far, "run", None)  # nothing is asked of the cluster
    monkeypatch.setattr(sys, "argv", ["air65", "fetch", str(site), "--every", "1"])
    with pytest.raises(SystemExit, match="at least 30 seconds"):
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


def test_a_cluster_that_lets_nobody_in_is_asked_less_and_less(
    far, ssh, monkeypatch, tmp_path, capsys
):
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 1:
            (ssh / "squeue").rename(ssh / "nothing")
        if len(waits) == 8:
            (ssh / "nothing").rename(ssh / "squeue")
        if len(waits) == 9:
            raise KeyboardInterrupt

    monkeypatch.setattr(cluster, "time", SimpleNamespace(sleep=sleep, strftime=time.strftime))
    with pytest.raises(KeyboardInterrupt):
        cluster.keep_fetching(far, tmp_path / "machines", 60.0)
    assert waits == [60, 120, 240, 480, 960, 1800, 1800, 1800, 60]
    assert capsys.readouterr().out.count("No trainings") == 1


def test_a_send_that_is_broken_off_did_not_go_well(tmp_path, monkeypatch):
    def broken_off(*_: object) -> None:
        raise KeyboardInterrupt

    site = tmp_path / "my-x.toml"
    site.write_text('name = "X"\nssh = "x"\nfolder = "/x"\njob = { time = "1:00:00" }')
    monkeypatch.setattr(cluster, "start", broken_off)
    monkeypatch.setattr(sys, "argv", ["air65", "send", str(site), "try.toml"])
    with pytest.raises(SystemExit, match="130"):
        cluster.main()
