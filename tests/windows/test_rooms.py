"""The scanned rooms that can be put round any flight, and how a log is chosen."""

import numpy as np
import pytest
import torch

from air65.windows import pick
from air65.windows.rooms import LARGEST, Scan, rooms, scan, small, stand

FAR_M = 3.0


def a_file(folder, *names):
    """Rooms that are 3 m away everywhere, each lighter than the one before."""
    path = folder / "rooms" / "some.pt"
    path.parent.mkdir(parents=True)
    k = len(names)
    light = torch.arange(1, k + 1)[:, None, None, None].expand(k, 60, 120, 3) / 10
    parts = {"light": light.half().clone(), "near": torch.full((k, 60, 120), 1 / FAR_M).half()}
    torch.save({"names": names, **parts, "height_m": torch.full((k,), 1.5)}, path)


def test_the_rooms_beside_the_runs_are_found_and_read(tmp_path):
    a_file(tmp_path, "old_hall", "attic")
    attic, hall = rooms([tmp_path, tmp_path / "nothing here"])
    assert (attic.title, hall.title, attic.place) == ("Attic", "Old hall", 1)
    told = scan(attic)
    assert told.light.max() == pytest.approx(0.2, abs=1e-3)
    assert told.height_m == 1.5
    dark, bright = small(hall), small(attic)
    assert dark.shape == (12, 20, 3) and dark.dtype == np.uint8
    assert dark.mean() < bright.mean()


def test_a_room_is_as_large_as_the_flight_needs():
    room = Scan(np.ones((60, 120, 3)), np.full((60, 120), 1 / FAR_M), 1.5)
    track = np.array([[4.0, 1.0, 0.0], [6.0, 1.0, -1.0]])
    spot, size = stand(room, track, track)
    assert size == 1.0
    assert spot == pytest.approx([5.0, 1.0, -1.5])  # over its middle, and its floor is the floor
    flown = np.array([[5.0, 1.0, -1.0], [5.0, 7.0, -1.0]])
    spot, size = stand(room, flown, track)
    assert 6.0 < size * FAR_M < 9.0
    _, size = stand(room, 100 * flown, track)
    assert size == LARGEST


def a_program(path, says):
    path.write_text(f"#!/bin/sh\n{says}\n", encoding="utf-8")
    path.chmod(0o755)


def test_a_log_is_chosen_with_the_file_window_of_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="only be chosen on Windows"):
        pick.pick()
    a_program(tmp_path / "wslpath", 'echo "/mnt/c/$2"')
    a_program(tmp_path / "powershell.exe", "printf 'a log.bbl\\r\\n'")
    assert str(pick.pick()) == "/mnt/c/a log.bbl"
    a_program(tmp_path / "powershell.exe", "exit 0")
    assert pick.pick() is None
    a_program(tmp_path / "powershell.exe", "exit 1")
    with pytest.raises(ValueError, match="did not open"):
        pick.pick()
