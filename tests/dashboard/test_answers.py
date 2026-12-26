"""Many who ask at once for what takes a while to work out."""

import socket
import threading
import time

from air65.dashboard.answers import FRESH_S, KEPT, Answers, hung_up


def here():
    return False


def test_all_who_ask_for_the_same_share_one_answer():
    answers, worked, got = Answers(), [], []

    def slowly():
        worked.append(1)
        time.sleep(0.05)
        return b"told"

    def ask():
        got.append(answers.one("a flight", slowly, here))

    asking = [threading.Thread(target=ask) for _ in range(8)]
    for one in asking:
        one.start()
    for one in asking:
        one.join()
    assert got == [b"told"] * 8 and len(worked) == 1


def test_one_is_worked_out_at_a_time():
    answers, at_work, most = Answers(), [], []

    def slowly():
        at_work.append(1)
        most.append(len(at_work))
        time.sleep(0.02)
        at_work.pop()
        return b"told"

    asking = [threading.Thread(target=answers.one, args=(n, slowly, here)) for n in range(6)]
    for one in asking:
        one.start()
    for one in asking:
        one.join()
    assert most == [1] * 6


def test_nothing_is_worked_out_for_who_has_gone():
    worked = []
    assert Answers().one("a flight", lambda: worked.append(1) or b"", lambda: True) is None
    assert not worked


def test_an_answer_that_failed_is_tried_again():
    answers = Answers()

    def fails():
        raise ValueError("damaged")

    for _ in range(2):
        try:
            answers.one("a flight", fails, here)
        except ValueError:
            continue
        raise AssertionError("it was not told")
    assert answers.one("a flight", lambda: b"told", here) == b"told"


def test_answers_are_kept_for_a_moment_and_only_a_few():
    now = [0.0]
    answers = Answers(lambda: now[0])
    for n in range(KEPT + 1):
        answers.one(n, lambda: b"old", here)
    assert answers.one(KEPT, lambda: b"new", here) == b"old"
    assert answers.one(0, lambda: b"new", here) == b"new"  # the first had to make room
    now[0] = FRESH_S
    assert answers.one(KEPT, lambda: b"new", here) == b"new"


def test_a_browser_that_closed_its_connection_has_hung_up():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        assert not hung_up(ours)
        theirs.send(b"more")
        assert not hung_up(ours) and ours.recv(4) == b"more"
        theirs.close()
        assert hung_up(ours)
