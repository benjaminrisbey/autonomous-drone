"""What the Guide screen explains, taken from the code that trains."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from air65.dashboard import guide, saved, words
from air65.dashboard.runs import STATES
from air65.physics.sim import STICK_HZ
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import HISTORY, ITSELF, Policy
from air65.training import ppo, train_circuit
from air65.training.ppo import save_policy
from air65.training.train_circuit import Lesson
from shared import there

LESSON = Lesson(("track1",), updates=100, drones=4096, last_crash=-8.0)
WENT_ON = replace(LESSON, carry_on=Path("runs/base.pt"))


def network_of(policy: Policy, folder: Path) -> dict[str, Any] | None:
    """What the guide says of a pilot's network, once the pilot is saved."""
    save_policy(policy, folder / "p.pt")
    return guide.network(saved.shapes(folder / "p.pt"))


def test_the_network_is_described_as_its_file_holds_it(tmp_path):
    policy = Policy(look=CIRCUIT_LOOK)
    network, inputs = there(network_of(policy, tmp_path)), CIRCUIT_LOOK + 4 * HISTORY
    assert (network["layers"][0], network["layers"][-1]) == (inputs, 4)
    assert sum(told["count"] for told in network["inputs"]) == inputs
    assert network["outputs"] == ["Roll", "Pitch", "Yaw", "Throttle"]
    assert network["numbers"] == sum(table.numel() for table in policy.act.parameters())
    between = len(network["layers"]) - 2
    assert network["says"] == (
        f"{inputs} numbers go in, {STICK_HZ:g} times a second, and four sticks come out. In "
        f"between are {between} layers of sums. All that the pilot has learnt is the "
        f"{network['numbers']:,} numbers those sums use."
    )


def test_the_judge_is_shown_what_the_pilot_cannot_know(tmp_path):
    judge = there(network_of(Policy(look=CIRCUIT_LOOK), tmp_path))["judge"]
    assert (judge["layers"][0], judge["layers"][-1]) == (2 * CIRCUIT_LOOK + 4 * HISTORY, 1)
    assert f"It is shown {CIRCUIT_LOOK} numbers more than the pilot" in judge["says"]
    blind = there(network_of(Policy(judge_sees_truth=False, look=CIRCUIT_LOOK), tmp_path))["judge"]
    assert blind["says"] == "A second network, the judge, is used only in training."
    assert blind["numbers"] < judge["numbers"]


def test_a_pilot_that_remembers_more_of_its_sticks_is_told_more(tmp_path):
    network = there(network_of(Policy(history=12, look=CIRCUIT_LOOK), tmp_path))
    sticks = network["inputs"][1]
    assert (sticks["name"], sticks["count"]) == ("Its own last sticks", 48)
    assert sticks["says"].startswith("The last 12 it sent.")
    assert network["layers"][0] == CIRCUIT_LOOK + 48


def test_a_pilot_that_knows_its_own_drone_is_told_that_as_well(tmp_path):
    policy = Policy(history=12, look=CIRCUIT_LOOK, knows_itself=True)
    inputs = there(network_of(policy, tmp_path))["inputs"]
    assert [(told["name"], told["count"]) for told in (inputs[1], inputs[-1])] == [
        ("Its own last sticks", 48),
        ("Its own drone", ITSELF),
    ]
    assert sum(told["count"] for told in inputs) == policy.inputs


def test_a_file_that_is_no_pilot_of_the_pipes_is_not_described(tmp_path):
    assert guide.network(None) is None
    assert guide.network({}) is None
    assert guide.network({"body.0.weight": (16, 3, 3, 3), "act.0.weight": (4, 16)}) is None
    assert network_of(Policy(), tmp_path) is None  # a pilot of the races through gates


def test_one_update_is_told_at_the_trainings_own_size(left):
    left.run("p", LESSON, upto=20)
    fly, score, judge, nudge = guide.update(left.one("p")[0])
    assert [step["name"] for step in (fly, score, judge, nudge)] == [
        "Fly",
        "Score",
        "Judge",
        "Nudge",
    ]
    assert fly["does"] == f"4,096 drones fly for {ppo.FRAMES / STICK_HZ:g} s"
    assert fly["says"].endswith(f"That gives {ppo.FRAMES * 4096:,} frames to learn from.")
    assert nudge["does"] == f"The pilot moves {ppo.PASSES * ppo.BATCHES} small steps"
    assert guide.update(None)[0]["does"].startswith(f"{Lesson(()).drones:,} drones fly for ")


def test_what_earns_points_is_told_at_the_trainings_own_prices(left, monkeypatch):
    left.run("from_scratch", LESSON, upto=20)
    left.run("went_on", WENT_ON, upto=20)
    by = {run.name: run for run in left.look()[0]}
    metre, gate, crash, little = guide.earns(by["from_scratch"])
    assert [row["points"] for row in (metre, gate, crash, little)] == [
        "+1",
        f"+{train_circuit.GATE:g}",
        f"{words.MINUS}8",
        "a little",
    ]
    first, (start, end) = ppo.Crashes().first, ppo.Crashes().grows
    assert crash["says"].startswith(
        f"The flight ends there. From scratch it starts at {-first:g} and grows between "
        f"{words.percent(start)} and {words.percent(end)} of the training"
    )
    assert guide.earns(by["went_on"])[2]["says"] == "The flight ends there."
    assert guide.earns(None)[2]["points"] == f"{words.MINUS}{-train_circuit.LAST_CRASH:g}"

    monkeypatch.setattr(train_circuit, "GATE", 0.75)  # the page follows the code that trains
    assert guide.earns(None)[1]["points"] == "+0.75"


def test_flying_close_to_pipes_costs_points_only_in_a_training_that_says_so(left):
    left.run("wary", replace(WENT_ON, close=-2.0), upto=20)
    left.run("free", WENT_ON, upto=20)
    wary, free = (guide.earns(left.one(name)[0]) for name in ("wary", "free"))
    added = [row for row in wary if row not in free]
    assert [(row["points"], row["what"]) for row in added] == [
        (f"{words.MINUS}2", "for every metre right beside a pipe")
    ]
    assert f"nothing from {100 * train_circuit.ENOUGH_AIR_M:g} cm on" in added[0]["says"]


def test_a_missed_gate_costs_points_only_in_a_training_that_says_so(left):
    left.run("strict", replace(WENT_ON, missed=-15.0), upto=20)
    left.run("free", WENT_ON, upto=20)
    strict, free = (guide.earns(left.one(name)[0]) for name in ("strict", "free"))
    [row] = [row for row in strict if row not in free]
    assert (row["points"], row["what"]) == (f"{words.MINUS}15", "for a missed gate")


def test_flying_fast_costs_points_only_in_a_training_that_was_given_a_pace(left):
    left.run("slow", replace(WENT_ON, pace=4.5), upto=20)
    left.run("free", WENT_ON, upto=20)
    slow, free = (guide.earns(left.one(name)[0]) for name in ("slow", "free"))
    assert slow[0]["says"] == "So whoever is quicker earns more, up to 4.5 m/s."
    assert free[0]["says"] == "So whoever is quicker earns more. There is no speed limit."
    assert (slow[1]["points"], slow[1]["what"]) == (
        f"{words.MINUS}{-train_circuit.TOO_FAST:g}",
        "a second for each m/s above 4.5",
    )
    assert slow[2:] == free[1:]


def test_doubt_costs_points_only_in_a_training_that_says_so(left):
    left.run("sure", replace(LESSON, by_camera=True, unsure=-3.0), upto=20)
    doubt = guide.earns(left.one("sure")[0])[-1]
    assert (doubt["points"], doubt["what"]) == (
        f"{words.MINUS}3",
        "a second for each metre of doubt",
    )
    assert f"up to {train_circuit.MOST_DOUBT_M:g} m" in doubt["says"]
    assert len(guide.earns(None)) == 4


def test_how_a_training_goes_from_start_to_end(left):
    left.run("from_scratch", LESSON, upto=20)
    left.run("went_on", WENT_ON, upto=20)
    by = {run.name: run for run in left.look()[0]}
    stages = guide.stages(by["from_scratch"])
    assert [(stage["name"], stage["look"]) for stage in stages] == [
        ("Starting", "n"),
        ("Learning", "y"),
        ("Settling", "y"),
        ("Testing", "b"),
        ("Finished", "g"),
    ]
    assert stages[1]["says"].startswith("It does 100 updates. It starts from a pilot that knows")
    assert stages[2]["says"].startswith(f"From {words.percent(ppo.FADES_FROM)} on, its steps")
    assert guide.stages(by["went_on"])[1]["says"] == (
        "It does 100 updates. It goes on from a pilot that can already fly."
    )
    assert guide.stages(None)[1]["says"].startswith("It does its updates. ")


def test_the_states_off_that_way_are_named_as_everywhere_else():
    off = ("levelling off", "stalled", "failed", "stopped", "waiting", "out of touch")
    told = guide.otherwise()
    assert [(row["name"], row["look"]) for row in told] == [STATES[key] for key in off]
    assert told[0]["says"].startswith("It has not beaten its best of 10 minutes ago.")
    assert told[1]["says"].startswith("Its program is there but has printed nothing for 60 s.")


def test_the_numbers_of_a_journal_are_explained_only_for_a_run_that_keeps_one(left):
    left.run("kept", LESSON, upto=20, noted={})
    left.run("none", LESSON, upto=20)
    by = {run.name: run for run in left.look()[0]}
    plain = guide.words(by["none"])
    assert guide.words(None) == plain
    told = guide.words(by["kept"])
    assert told[: len(plain)] == plain
    assert [entry["word"] for entry in told[len(plain) :]] == [
        "Change",
        "Foreseen",
        "Held back",
        "Judge's error",
        "Pull",
    ]
    assert told[len(plain)]["says"].startswith(
        f"How far an update moved the pilot's choices. The training aims at {ppo.KL_TARGET:g}: "
    )


def test_everything_the_guide_shows(left):
    pilot = left.run("p", LESSON, upto=20)
    told = guide.guide(left.one("p")[0], saved.shapes(pilot))
    assert list(told) == ["name", "network", "update", "earns", "stages", "otherwise", "words"]
    assert (told["name"], told["network"]["layers"][-1]) == ("p", 4)
    assert told["words"][0]["word"] == "Update"
    assert all(entry["word"] and entry["says"] for entry in told["words"])

    without = guide.guide(None, None)
    assert (without["name"], without["network"]) == (None, None)
    assert [len(without[part]) for part in ("update", "earns", "stages", "otherwise")] == [
        4,
        4,
        5,
        6,
    ]
