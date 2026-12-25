"""Calculations in a process of their own."""

import os

import pytest
import torch

from air65.station.aside import GIVES_WAY, aside


def test_the_answer_comes_from_another_process():
    assert aside(os.getpid) != os.getpid()


def test_tensors_come_back_whole():
    assert torch.equal(aside(torch.arange, 3), torch.arange(3))


@pytest.mark.skipif(not hasattr(os, "getpriority"), reason="Windows has no such thing")
def test_it_gives_way_to_a_pilot():
    here = os.getpriority(os.PRIO_PROCESS, 0)
    assert aside(os.getpriority, os.PRIO_PROCESS, 0) == min(19, here + GIVES_WAY)


def test_what_goes_wrong_is_said_here():
    with pytest.raises(RuntimeError, match="ValueError: invalid literal"):
        aside(int, "seven")


def test_a_process_that_dies_is_noticed():
    with pytest.raises(RuntimeError, match="ended with code 3"):
        aside(os._exit, 3)
