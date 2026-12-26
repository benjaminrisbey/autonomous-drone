"""Reading what a training prints into its log."""

import math

import pytest

from air65.training import logs
from air65.training.logs import Log, Reader, step
from air65.trials.details import Details
from air65.trials.racers import Raced
from shared import there


def taken(lines: list[str]) -> Log:
    log = Log()
    for line in lines:
        log.take(line)
    return log


def updates(log: Log) -> list[int]:
    return [step.update for step in log.steps]


def test_a_line_of_progress_is_read_as_a_pilots_training_prints_it(left):
    now = there(step(left.line(40, reward=6.25, gates=3.5, crashes=0.125, gave_up=0.004)))
    assert (now.update, now.elapsed_s, now.counts) == (40, 80.0, "M frames")
    assert now.speed == pytest.approx(0.5)
    assert list(now.values) == ["reward", "gates", "crashes", "gave_up", "spread", "step"]
    assert now.values == pytest.approx(
        {"reward": 6.25, "gates": 3.5, "crashes": 0.125, "gave_up": 0.004, "spread": 0.3}
        | {"step": 1e-4}
    )


def test_a_number_that_has_run_away_is_still_read(left):
    now = there(step(left.line(40, reward=math.nan, crashes=math.inf)))
    assert math.isnan(now.values["reward"])
    assert now.values["crashes"] == math.inf
    assert now.values["gates"] == 3.0


def test_a_line_of_progress_is_read_as_a_detectors_training_prints_it():
    # The line that train_detector.py prints every twenty seconds.
    elapsed, done, rate, loss = 120.4, 340, 2150.0, 0.4123
    printed = f"{elapsed:5.0f} s  update {done:6}  {rate:5.0f} pictures/s  loss {loss:.3f}"
    now = there(step(printed))
    assert (now.update, now.elapsed_s, now.speed, now.counts) == (340, 120.0, 2150.0, "pictures")
    assert now.values == {"loss": 0.412}


def test_other_lines_are_no_progress(left):
    assert step("resuming after 20 s, update 10") is None
    assert step(left.test("track1", 872)) is None
    assert logs.tested(left.line(40)) is None


def test_a_test_is_read_as_the_race_says_it(left):
    flown = there(logs.tested(left.test("track1", 872, run_s=9.26)))
    assert (flown.circuit, flown.finished, flown.drones) == ("track1", 872, 1000)
    assert (flown.laps, flown.laps_timed, flown.label) == (10, 3, "")
    assert (flown.run_s, flown.best_run_s, flown.best_lap_s) == (9.26, 8.26, 2.72)
    assert flown.fastest_mps == 13.5


def test_a_test_from_before_the_line_said_whose_laps_these_are_is_still_read():
    line = str(Raced("track2", 1000, 10, 868, 10.7, 10.1, 3.3, 11.9))
    before = line.replace("The middle one's best 3", "3")
    assert before != line
    assert logs.tested(before) == logs.tested(line) is not None


MORE = Details(
    "track1", 90, 40, 5, 31, 9.1, 9.6, 11.2, 10.667, 868, [2.8, 2.7, 2.76], True, 7, 12.31, False
)


def test_the_details_in_the_line_after_a_test_are_that_tests(left):
    log = taken([left.line(5), left.test("track1", 872), str(MORE), left.test("track2", 800)])
    assert [test.details for test in log.tests] == [MORE, None]
    assert log.said == []


def test_details_of_another_test_or_from_a_later_version_are_left_alone(left):
    later = str(MORE).replace('"crashed"', '"landed"')
    log = taken([left.line(5), left.test("track2", 800), str(MORE), left.test("track1", 9), later])
    assert [test.details for test in log.tests] == [None, None]


def test_a_test_that_nobody_finished_has_no_times():
    flown = there(logs.tested(str(Raced("track2", 16, 10, 0, math.nan, math.inf, math.inf, 4.2))))
    assert (flown.circuit, flown.finished, flown.drones) == ("track2", 0, 16)
    assert math.isnan(flown.run_s)
    assert flown.best_lap_s == math.inf


def test_what_a_line_says_before_its_test_is_the_tests_label(left):
    assert there(logs.tested("stand-in: " + left.test("track1", 700))).label == "stand-in"
    assert there(logs.tested("   by camera  " + left.test("track1", 700))).label == "by camera"


def test_a_training_that_begins_anew_in_the_same_file_replaces_the_one_before(left):
    first = [left.line(5), left.line(10), left.test("track1", 500)]
    log = taken([*first, left.line(5), left.line(10), left.line(15)])
    assert updates(log) == [5, 10, 15]
    assert log.tests == []
    assert log.started == 2


def test_a_training_that_goes_on_drops_what_it_printed_after_it_last_saved(left):
    stopped = ["Traceback (most recent call last):", "KeyboardInterrupt"]
    before = [left.line(5), left.line(10), left.line(15), *stopped]
    log = taken([*before, "resuming after 20 s, update 10", left.line(15), left.line(20)])
    assert updates(log) == [5, 10, 15, 20]
    assert (log.resumed, log.started, log.broke) == ([10], 1, None)


def test_the_error_a_training_ended_with_is_kept(left):
    error = [
        "Traceback (most recent call last):",
        '  File "ppo.py", line 204, in learn',
        "torch.OutOfMemoryError: CUDA out of memory.",
    ]
    log = taken([left.line(5), "compiling", *error])
    assert log.error == error
    assert log.broke == "torch.OutOfMemoryError: CUDA out of memory."
    assert log.said == ["compiling"]


def test_warnings_and_empty_lines_are_left_out_of_what_it_said():
    warned = ["/site/torch/graph.py:12: UserWarning: the graph is empty", "  warn_once(", "", "  "]
    assert taken([*warned, "building 16384 drones"]).said == ["building 16384 drones"]


def test_a_log_is_read_a_little_at_a_time_as_it_grows(left):
    path = left.log("p", [left.line(5)])
    reader, half = Reader(path, Log), 20
    assert updates(reader.read()) == [5]
    with path.open("a", encoding="utf-8") as file:
        file.write(left.line(10) + "\n" + left.line(15)[:half])  # its last line half written
    assert updates(reader.read()) == [5, 10]
    with path.open("a", encoding="utf-8") as file:
        file.write(left.line(15)[half:] + "\n")
    log = reader.read()
    assert updates(log) == [5, 10, 15]
    assert log.started == 1  # nothing was read twice


def test_a_log_that_was_written_anew_or_is_gone_is_read_from_its_start(left):
    path = left.log("p", [left.line(5), left.line(10), left.line(15)])
    reader = Reader(path, Log)
    reader.read()
    left.log("p", [left.line(5)])
    log = reader.read()
    assert (updates(log), log.started) == ([5], 1)
    path.unlink()
    assert reader.read().steps == []


def test_a_new_log_that_begins_as_the_old_one_did_is_read_from_its_start(left):
    path = left.log("p", ["compiling", left.line(5), left.line(10, reward=1.0)])
    reader = Reader(path, Log)
    reader.read()
    left.log("p", ["compiling", left.line(5), left.line(10, reward=2.0), left.line(15)])
    log = reader.read()
    assert (updates(log), log.started) == ([5, 10, 15], 1)
    assert log.steps[1].values["reward"] == 2.0


def test_a_folder_that_is_called_a_log_says_nothing(left):
    (left.folder / "old.log").mkdir()
    left.log("p", [left.line(5)])
    assert Reader(left.folder / "old.log", Log).read().steps == []
    assert [run.name for run in left.look()[0]] == ["p"]


def test_a_file_that_was_written_anew_and_is_longer_than_it_was_is_read_from_its_start(left):
    path = left.log("p", ["compiling", left.line(5)])
    reader = Reader(path, Log)
    assert reader.read().said == ["compiling"]
    left.log("p", ["building 64 drones", left.line(5), left.line(10), left.line(15)])
    log = reader.read()
    assert (log.said, updates(log), log.started) == (["building 64 drones"], [5, 10, 15], 1)
