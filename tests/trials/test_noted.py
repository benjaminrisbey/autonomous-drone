"""What was worked out of a log is found again, as long as the log is the same."""

import threading
import time

import pytest

from air65.trials import noted as module
from air65.trials.noted import keep_in, noted


@pytest.fixture
def made(monkeypatch, tmp_path):
    """Works something out, and has a list of how often it did."""
    monkeypatch.setattr(module, "_places", [])
    times = []

    def make():
        times.append(1)
        return {"score": 97, "none": None}

    return lambda changed=1: noted("score", tmp_path / "one.jsonl", changed, make), times


def test_it_is_worked_out_once_for_each_change_of_the_file(made, tmp_path):
    ask, times = made
    keep_in(tmp_path / "kept")
    assert ask() == ask() == {"score": 97, "none": None}
    assert len(times) == 1
    ask(changed=2)
    assert len(times) == 2


def test_nothing_is_kept_before_a_folder_is_named(made, tmp_path):
    ask, times = made
    assert ask() == ask()
    assert len(times) == 2
    assert not list(tmp_path.iterdir())


def test_a_damaged_note_and_one_of_other_code_count_for_nothing(made, tmp_path, monkeypatch):
    ask, times = made
    keep_in(tmp_path)
    ask()
    (note,) = tmp_path.rglob("*.json")
    note.write_text("{", encoding="utf-8")
    assert ask()["score"] == 97
    assert len(times) == 2
    monkeypatch.setattr(module, "_version", lambda: "another")
    keep_in(tmp_path)
    ask()
    assert len(times) == 3


def test_many_who_ask_at_once_have_it_worked_out_once(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_places", [])
    keep_in(tmp_path)
    times, answers = [], []

    def make():
        times.append(1)
        time.sleep(0.05)
        return [1]

    def ask():
        answers.append(noted("motors", tmp_path / "one.jsonl", 1, make))

    asking = [threading.Thread(target=ask) for _ in range(8)]
    for one in asking:
        one.start()
    for one in asking:
        one.join()
    assert (len(times), answers) == (1, [[1]] * 8)
