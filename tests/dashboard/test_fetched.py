"""The trainings of other machines, as `air65 cluster fetch` leaves them here."""

import json
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from air65.clusters.fetch import STATE
from air65.clusters.record import FAILED, FINISHED, GONE, RUNNING, STOPPED, WAITING
from air65.clusters.site import Site
from air65.clusters.slurm import Queued
from air65.dashboard import shown
from air65.dashboard.fetched import CLOCKS_S, MISSED, SLOW_S, fetched
from air65.dashboard.runs import QUIET_S, QUIET_STARTING_S, Run, Runs, parent
from air65.dashboard.words import lasting
from air65.training.logs import GAVE_UP
from air65.training.train_circuit import Lesson
from shared import FETCH_TAKES_S, there, whole_minutes

LESSON = Lesson(("track1",), updates=3000)
OVERDUE_S = MISSED * 60.0 + SLOW_S
LAPTOP = Site("Laptop", "somewhere", "/scratch/air65", {"time": "04:00:00"})


@pytest.fixture
def cluster(left):
    """The folder here of a cluster's runs."""
    return left.within("machines/cluster")


def look(left, now: float) -> dict[str, Run]:
    """Every run in the folder and in those of other machines in it, by what the page calls it."""
    return {run.key: run for run in Runs([left.folder]).look(now)}


def states(left, now: float) -> dict[str, str]:
    return {key: run.state(now) for key, run in look(left, now).items()}


def test_what_a_fetch_wrote_is_read_with_its_times_by_this_computers_clock(cluster):
    cluster.run("p", LESSON, upto=20)
    came = cluster.fetched({"p": RUNNING, "q": (WAITING, "no graphics card is free")})
    far = there(fetched(cluster.folder))
    assert (far.name, far.every_s, far.ahead_s) == ("Cluster", 60.0, 0.0)
    assert came - far.at == pytest.approx(2.0, abs=0.1)
    p, q = far.jobs["p"], far.jobs["q"]
    assert (p.state, p.node, p.tries) == (RUNNING, "gpu04", 1)
    assert (q.state, q.why, q.began, q.until) == (WAITING, "no graphics card is free", None, None)
    assert far.at - there(p.saved) == pytest.approx(1.0)
    assert there(p.until) - far.at == pytest.approx(3600.0)

    # A clock there that is five minutes behind this one's: the same moments, by this one.
    came = cluster.fetched({"p": RUNNING}, ahead_s=300.0)
    far = there(fetched(cluster.folder))
    assert far.ahead_s == pytest.approx(302.0, abs=0.1)  # with what the fetch took
    assert far.at == pytest.approx(came, abs=0.1)
    assert far.at - there(far.jobs["p"].saved) == pytest.approx(1.0)
    cluster.fetched({"p": RUNNING}, ahead_s=CLOCKS_S / 2)
    assert there(fetched(cluster.folder)).ahead_s == 0.0


@pytest.mark.parametrize("told", ["", "[]", "{}", '{"name": "C", "at": "noon", "runs": {}}'])
def test_a_folder_whose_state_cannot_be_read_has_no_runs(left, cluster, told):
    cluster.run("p", LESSON, upto=20)
    left.run("here", LESSON, upto=20)
    (cluster.folder / STATE).write_text(told, encoding="utf-8")
    assert fetched(cluster.folder) is None
    assert [*look(left, time.time())] == ["here"]
    (cluster.folder / STATE).unlink()  # as while the first fetch is under way
    assert [*look(left, time.time())] == ["here"]


def test_the_card_of_a_training_is_the_last_that_was_written_down_whole(cluster):
    cluster.fetched({"p": RUNNING})
    far = there(fetched(cluster.folder))
    assert far.card("p") is None
    kept = cluster.folder / "p.card"
    lines = [f"{busy}, 14000, 40960, 61, 250.3, A Card\n" for busy in range(100)]
    kept.write_text("".join(lines) + "100, 20", encoding="utf-8")
    card = there(far.card("p"))
    assert (card.name, card.busy, card.total_mb) == ("A Card", 0.99, 40960.0)
    kept.write_text("97, 14000", encoding="utf-8")
    assert far.card("p") is None


def test_a_training_there_is_in_the_state_that_its_files_and_the_queue_say(left, cluster):
    cluster.run("learns", LESSON, upto=60)
    cluster.run("tests", LESSON)
    cluster.run("through", LESSON, then=[left.test("track1", 870)])
    cluster.run("cut", LESSON, upto=60)
    cluster.run("forgotten", LESSON, upto=60)
    cluster.run("killed", LESSON, upto=60)
    cluster.run("later", LESSON, upto=60)  # its time was up, and it is in the queue again
    left.run("here", LESSON, upto=60)
    # Its program ended as it should, but not because it was through.
    cluster.run("fell_behind", LESSON, upto=60, then=[f"{GAVE_UP} 50 % of its updates"])
    trainings = {"learns": RUNNING, "tests": RUNNING, "through": FINISHED, "cut": STOPPED}
    trainings |= {"fell_behind": FINISHED}
    trainings |= {"forgotten": GONE, "killed": FAILED, "later": WAITING, "new": WAITING}
    now = cluster.fetched(trainings)
    assert states(left, now) == {
        "learns": "learning",
        "tests": "testing",
        "through": "finished",
        "cut": "stopped",
        "fell_behind": "stopped",
        "forgotten": "stopped",
        "killed": "failed",
        "later": "waiting",
        "new": "waiting",
        "here": "stopped",
    }
    # Those that run come first, then those that wait to, and then the newest.
    assert [*look(left, now)][:4] == ["learns", "tests", "later", "new"]


def test_a_training_there_is_shown_as_it_was_when_its_files_were_fetched(left, cluster):
    cluster.run("p", LESSON, upto=60)
    now = cluster.fetched({"p": RUNNING}, ago_s=100.0) + 100.0
    run = look(left, now)["p"]
    assert run.state(now) == "learning"  # its last line is not from 100 s ago, but from then
    assert run.quiet_s(now) == pytest.approx(1.0)

    # Silent there for longer than a training is. The log may be one fetch behind, no more.
    for quiet_s, state in ((QUIET_S + 50.0, "learning"), (QUIET_S + 70.0, "stalled")):
        at = there(run.far).at - quiet_s
        os.utime(cluster.folder / "p.log", (at, at))
        assert states(left, now) == {"p": state}


def test_a_machine_is_out_of_touch_once_its_fetches_are_overdue(left, cluster):
    cluster.run("runs", LESSON, upto=60)
    cluster.run("over", LESSON, upto=60, then=["Traceback (most recent call last):", "Error: no"])
    trainings = {"runs": RUNNING, "waits": WAITING, "over": FAILED}
    came = cluster.fetched(trainings)
    known = {"runs": "learning", "waits": "waiting", "over": "failed"}
    assert states(left, came + OVERDUE_S - 1) == known
    lost = "out of touch"
    assert states(left, came + OVERDUE_S + 1) == {"runs": lost, "waits": lost, "over": "failed"}

    # One that is only asked by hand is not expected to say more.
    came = cluster.fetched(trainings, every_s=None)
    assert states(left, came + 86400.0) == known


def test_a_training_that_goes_on_there_is_starting_until_it_prints_again(left, cluster):
    cluster.run("p", LESSON, upto=60)
    now = cluster.fetched({"p": RUNNING}, began_s_ago=30.0, tries=2)
    run = look(left, now)["p"]
    before = there(run.far).at - 7200.0  # its last line, before it waited for two hours
    os.utime(cluster.folder / "p.log", (before, before))
    assert states(left, now) == {"p": "starting"}
    with (cluster.folder / "p.log").open("a") as log:
        log.write("resuming after 110 s, update 55\n")
    os.utime(cluster.folder / "p.log", (there(run.far).at, there(run.far).at))
    assert states(left, now) == {"p": "starting"}
    now = cluster.fetched({"p": RUNNING}, began_s_ago=QUIET_STARTING_S + 200.0, tries=2)
    os.utime(cluster.folder / "p.log", (before, before))
    assert states(left, now) == {"p": "stalled"}
    with (cluster.folder / "p.log").open("a") as log:
        log.write(left.line(60) + "\n")
    os.utime(cluster.folder / "p.log", (now, now))
    assert states(left, now) == {"p": "learning"}


def test_the_same_recipe_here_and_there_makes_sisters(left, cluster):
    pilot = left.run("sure", replace(LESSON, updates=20))
    left.run("here", replace(LESSON, carry_on=pilot), upto=20)
    sent = Path("given/0123456789ab") / pilot.name  # where a batch puts it on the cluster
    cluster.run("s1", replace(LESSON, carry_on=sent, seed=1), upto=20)
    cluster.run("here", replace(LESSON, carry_on=sent, seed=2), upto=20, reward=6.0)
    now = cluster.fetched({"s1": RUNNING, "here": RUNNING})
    runs = look(left, now)
    assert set(runs) == {"sure", "here (runs)", "here (cluster)", "s1"}
    assert [run.key for run in runs["here (runs)"].sisters] == ["here (cluster)", "s1"]
    assert parent(runs["s1"]) == "sure"
    told = shown.summary(runs["s1"], now)
    assert (told["machine"], told["tries"]) == ("Cluster", ["seed 1"])


def test_a_training_there_that_was_also_copied_here_is_one_run_and_still_there(left, cluster):
    cluster.run("p", LESSON, upto=60)
    now = cluster.fetched({"p": WAITING})
    for file in cluster.folder.glob("p.*"):
        os.utime(shutil.copy(file, left.folder), (now - 3600.0, now - 3600.0))
    (run,) = look(left, now).values()
    assert (run.folder, run.state(now)) == (cluster.folder, "waiting")
    assert run.copies == [left.folder]


def test_a_training_sent_to_a_queue_on_this_very_computer_is_one_run(left, cluster):
    # It is written in the queue's own folder, and the dashboard fetches it from there as well.
    queue = left.elsewhere("queue")
    queue.run("p", LESSON, upto=60)
    shutil.copy(queue.folder / "p.log", cluster.folder)
    queue.run("p", LESSON, upto=100)
    now = cluster.fetched({"p": RUNNING, "q": WAITING})
    began = there(look(left, now)["p"].began)
    book, writing = Runs([left.folder, queue.folder]), {queue.folder / "p.log": began + 2.0}

    def listed() -> list[tuple[str, Path, bool]]:
        return [(run.key, run.folder, run.alive) for run in book.look(now, writing)]

    once = [("p", queue.folder, True), ("q", cluster.folder, False)]
    assert listed() == once
    shutil.copy(queue.folder / "p.log", cluster.folder)  # as far as it is written there
    assert listed() == once
    (cluster.folder / "p.log").unlink()  # none of it is fetched yet
    assert listed() == once
    writing[queue.folder / "p.log"] = began + 3600.0  # another of that name, by hand
    assert len(listed()) == 3
    # Once it is over, it is told of as the queue knows it.
    shutil.copy(queue.folder / "p.log", cluster.folder)
    writing.clear()
    assert [folder for key, folder, _ in listed() if key == "p"] == [cluster.folder]


def said(left, name: str, now: float) -> dict[str, Any]:
    """What the screens say of a run in words."""
    told = shown.summary(look(left, now)[name], now)
    return {key: told[key] for key in ("line", "tag", "why", "left", "heard", "waits")}


def test_a_training_there_says_where_it_is_and_how_far(left, cluster):
    cluster.run("p", LESSON, upto=500)
    now = cluster.fetched({"p": RUNNING, "q": (WAITING, "no graphics card is free")})
    told = said(left, "p", now)
    assert told["tag"] == "Update 495 of 3,000, on Cluster"
    left_s = whole_minutes(now, 5010 - FETCH_TAKES_S)
    assert told["line"] == f"Update 495 of 3,000, about {lasting(left_s)} left"
    # An hour later it has an hour less to go, as far as can be told from here.
    late = said(left, "p", now + 3600.0)
    assert (late["line"], late["left"]) == (
        f"No word since {late['heard']}, update 495 of 3,000",
        None,
    )
    assert late["tag"] == "No word from Cluster for 1 h"
    assert late["why"].startswith(
        f"It was running on Cluster when last heard from, {late['heard']}."
    )

    waits = said(left, "q", now)
    assert waits["line"] == "Waiting, no numbers yet: no graphics card is free"
    assert waits["why"] == "It waits for its turn on Cluster: no graphics card is free."
    assert waits["heard"].startswith("sent ")
    assert (waits["waits"], told["waits"]) == (True, False)


def test_what_was_fetched_by_hand_says_when_that_was(left, cluster):
    cluster.run("p", LESSON, upto=500)
    now = cluster.fetched({"p": RUNNING, "q": WAITING}, every_s=None, ago_s=3000.0) + 3000.0
    then = shown.when(now - 3000.0, now)
    told = said(left, "p", now)
    left_s = whole_minutes(now, 5010 - 3000 - FETCH_TAKES_S)
    assert told["line"] == f"Update 495 of 3,000, about {lasting(left_s)} left, as of {then}"
    assert told["why"].endswith(f"Last fetched {then}.")
    assert said(left, "q", now)["line"] == f"Waiting, no numbers yet, as of {then}"
    assert said(left, "p", now + 3600.0)["left"] is None  # by now it should be through


@pytest.mark.parametrize(
    ("state", "why", "says"),
    [
        (
            FAILED,
            "the program was ended by SIGKILL",
            "It ended with an error: the program was ended by SIGKILL",
        ),
        (
            STOPPED,
            "the cluster ended it",
            (
                "It ended before it was through: the cluster ended it. Its batch, sent again, "
                "goes on with it."
            ),
        ),
        (
            GONE,
            "",
            (
                "It ended before it was through: it was running, and the cluster no longer knows "
                "it. Send the batch again."
            ),
        ),
    ],
)
def test_why_a_training_there_ended_is_what_the_queue_says(left, cluster, state, why, says):
    cluster.run("p", LESSON, upto=60)
    now = cluster.fetched({"p": (state, why)})
    run = look(left, now)["p"]
    assert shown.summary(run, now)["why"] == says


def test_where_a_training_is_has_its_card_and_what_the_queue_says(left, cluster):
    left.run("here", LESSON, upto=20)
    cluster.run("p", LESSON, upto=60)
    (cluster.folder / "p.card").write_text("97, 14000, 40960, 61, 250.3, A Card\n")
    now = cluster.fetched({"p": RUNNING, "q": WAITING}, tries=3) + 20.0
    runs = look(left, now)
    assert shown.place(runs["here"], now) is None
    place = there(shown.place(runs["p"], now))
    rows = {row["name"]: row["value"] for row in place["rows"]}
    assert (place["name"], place["heard"]) == ("Cluster", "fetched 20 s ago")
    assert place["command"] == "train-circuit --seed=1 --tune 'my own.txt'"
    assert rows["Its card"] == "A Card, 97 % busy, 61 °C"
    assert rows["The card's memory"] == "13.7 of 40.0 GB in use"
    assert rows["Runs on"] == "gpu04"
    assert rows["Started"].startswith("3 times, last ")
    assert rows["May run until"].endswith(", and then goes on later")
    assert "Sent" not in rows  # it is long since it waited
    assert there(shown.place(runs["p"], now + 3600.0))["heard"].startswith("no word since ")

    waits = there(shown.place(runs["q"], now))
    assert [row["name"] for row in waits["rows"]] == ["Sent"]


def test_the_health_of_a_training_there_is_as_of_its_fetch(left, cluster):
    cluster.run("p", LESSON, upto=60)
    now = cluster.fetched({"p": RUNNING}, ago_s=90.0) + 90.0
    run = look(left, now)["p"]
    checks = {check["name"]: check for check in shown.checks(run, now, card_full=0.4)}
    assert all(check["ok"] for check in checks.values())
    assert checks["Still writing"]["says"] == "last line 1 s before the last news"
    assert checks["Saved lately"]["says"] == "pilot file written 1 s before the last news"


def test_the_other_machines_are_counted_and_missed(left, cluster):
    cluster.run("p", LESSON, upto=60)
    cluster.run("over", LESSON, then=[left.test("track1", 870)])
    came = cluster.fetched({"p": RUNNING, "q": WAITING, "r": WAITING, "over": FINISHED})
    laptop = left.within("machines/laptop")
    laptop.run("s", LESSON, upto=60)
    laptop.fetched({"s": RUNNING}, LAPTOP, every_s=None)
    book, now = Runs([left.folder]), came + 20.0
    runs = book.look(now)
    told = shown.machines(book.machines, runs, now)
    assert told[0] == {
        "name": "Cluster",
        "value": "1 running, 2 waiting, fetched 20 s ago",
        "lost": False,
        "heard": "20 s ago",
    }
    assert told[1]["value"].startswith("1 running, fetched today ")
    # The one of a queue that runs on this very machine is counted there, so none is said to run.
    waits = [run for run in runs if run.name in "qr"]
    assert shown.machines(book.machines, waits, now)[0]["value"].startswith("2 waiting, fetched")
    assert shown.machines(book.machines, [], now)[0]["value"].startswith("0 running, fetched")
    says = [event["says"] for event in shown.events(runs, now)]
    assert "p began on Cluster" in says
    assert "over finished on Cluster: 870 of 1,000 flew clean" in says
    assert len(says) == 3  # with the laptop's: of those that wait, nothing has happened yet

    now = came + OVERDUE_S + 1
    lost = shown.machines(book.machines, runs, now)
    assert [one["lost"] for one in lost] == [True, False]
    assert lost[0]["value"].startswith("1 running, 2 waiting, no word since ")
    assert "Last word from Cluster" in [event["says"] for event in shown.events(runs, now)]


def test_a_batch_there_is_one_event_apart_from_what_began_here(left, cluster):
    names = [f"s{number}" for number in range(5)]
    for name in names:
        cluster.run(name, LESSON, upto=20)
    left.run("here", LESSON, upto=20)
    now = cluster.fetched(dict.fromkeys(names, RUNNING), tries=2, began_s_ago=60.0)
    log = left.folder / "here.log"
    runs = Runs([left.folder]).look(now, {log: now - 61.0})
    says = [event["says"] for event in shown.events(runs, now)]
    assert "5 trainings began again on Cluster: s0, s1 and 3 more" in says
    assert "here began" in says


def test_a_job_with_no_end_in_sight_says_none(left, cluster):
    cluster.run("p", LESSON, upto=20)
    now = cluster.fetched({"p": RUNNING}, queued=Queued("77_0", going=True))
    run = look(left, now)["p"]
    names = [row["name"] for row in there(shown.place(run, now))["rows"]]
    assert "May run until" not in names


def test_a_machine_is_read_again_only_when_something_was_fetched(left, cluster, monkeypatch):
    cluster.fetched({"p": WAITING})
    book, asked = Runs([left.folder]), []
    real = json.loads
    monkeypatch.setattr(json, "loads", lambda text: asked.append(1) or real(text))
    for _ in range(3):
        assert [run.name for run in book.look(time.time())] == ["p"]
    assert len(asked) == 1
    cluster.fetched({"p": WAITING, "q": WAITING})
    assert [run.name for run in book.look(time.time())] == ["p", "q"]
    assert len(asked) == 2
