"""The scanned rooms that can be put round any flight, and how a log is chosen."""

import numpy as np
import pytest
import torch

from air65.tracks.circuit import load
from air65.trials.best_run import FOUND, track_of
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.real_rooms import RealRooms
from air65.windows import pick
from air65.windows.again import Again, Camera, Shot, turning
from air65.windows.rooms import (
    DEEP,
    LARGEST,
    Scan,
    Walls,
    fit,
    needed,
    real,
    rooms,
    scan,
    small,
    stand,
    walls,
)
from air65.windows.take import taken

FAR_M = 3.0


def a_file(folder, *names, kept="rooms"):
    """Rooms that are 3 m away everywhere, each lighter than the one before."""
    path = folder / kept / "some.pt"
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


def test_the_same_rooms_with_depth_are_not_listed_twice(tmp_path):
    a_file(tmp_path, "attic")
    a_file(tmp_path, "attic", kept=DEEP)
    (flat,), (deep,) = rooms([tmp_path]), rooms([tmp_path], DEEP)
    assert flat.name == deep.name and flat.path != deep.path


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


def an_empty_room(far_m=4.0, height_m=1.5):
    """Round, with a floor. (90, 180), as near as things are in each direction."""
    down = (np.arange(90) + 0.5) / 90 * np.pi - np.pi / 2
    floor = np.sin(np.maximum(down, 0.0)) / height_m
    return np.maximum(floor, 1 / far_m)[:, None].repeat(180, axis=1)


def test_a_track_fits_only_where_nothing_is_in_its_way():
    places = needed(track_of(load(["track1"]), "track1"), np.array([[0.3, 0.9, 0.0]]))
    near = an_empty_room()
    at = fit(Walls(near, 1.5), places)
    assert at and at.size == 1.0 and at.turn == 0.0
    assert np.abs(at.spot[:2] - (places.min(0) + places.max(0))[:2] / 2).max() < 1e-6
    near[:, 80:100] = 1 / 0.7  # a door right ahead of the spot: the track goes beside it
    moved = fit(Walls(near, 1.5), places)
    assert moved and np.linalg.norm(moved.spot - at.spot) > 0.4
    assert fit(Walls(an_empty_room(far_m=1.0), 1.5), places) is None


def test_the_nearest_thing_counts_in_each_direction(tmp_path):
    a_file(tmp_path, "attic")
    path = tmp_path / "rooms/some.pt"
    told = torch.load(path, weights_only=True)
    told["near"][0, 9, 17] = 2.0  # a thin post, half a metre away
    torch.save(told, path)
    found = walls(rooms([tmp_path])[0])
    assert found.near.shape == (7, 15) and found.near[1, 2] == 2.0
    assert (found.near > 1.0).sum() == 1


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


def a_flight(pictures):
    """Hovering before the first gate, with a picture in every second row."""
    track, k = track_of(load(["track1"]), "track1"), 2 * pictures
    middle, across = (np.array(track[name][0]) for name in ("middle", "across"))
    ahead = np.array([across[1], -across[0]]) / np.linalg.norm(across[:2])
    place = [*(middle[:2] - 1.5 * ahead), middle[2]]
    yaw = np.arctan2(ahead[1], ahead[0]) / 2
    rows = {
        "position": [place] * k,
        "attitude": [[np.cos(yaw), 0.0, 0.0, np.sin(yaw)]] * k,
        "velocity": [[0.0, 0.0, 0.0]] * k,
        "picture": [i // 2 for i in range(k)],
    }
    told = {"kind": "log", "pilot": "", "source": "Real", "dt": 0.01, "track": track, "rows": rows}
    many = [{"at": 2 * i, "marks": []} for i in range(pictures)]
    return taken(told | {"pictures": many, "lens": vars(Lens())})


def test_what_the_network_gets_is_drawn_in_the_chosen_room(tmp_path):
    grey = torch.full((720, 1440, 3), 0.4)
    (tmp_path / "rooms").mkdir()
    RealRooms.of("grey", grey, torch.full((720, 1440), 6.0), 1.5).save(tmp_path / "rooms/some.pt")
    take, (room,) = a_flight(2), rooms([tmp_path])
    spot, size = stand(scan(room), take.flyers[0].place, np.array(take.track["joints"]))
    (shot,) = Camera(take, real(room), spot, size, "cpu").shots([1])
    assert shot.pixels.shape == (HEIGHT, WIDTH, 3) and shot.pixels.dtype == np.uint8
    kinds = [kind for _, _, kind in shot.marks]
    assert kinds.count(FOUND) >= 3  # the real detector looked at it


class Slowly:
    """A camera whose pictures are as bright as their number."""

    at_once = 3

    def __init__(self):
        self.asked = []

    def shots(self, which):
        self.asked.append(which)
        return [Shot(np.full((1, 1, 3), i, np.uint8), [[1.0, 2.0, FOUND]]) for i in which]


def test_the_pictures_that_are_needed_next_are_drawn_first():
    def full():
        raise RuntimeError("out of memory\nmore of it")

    again = Again(take := a_flight(8), full)
    again.worker.join()
    assert again.failed == "out of memory"
    assert again.at(0.1) is None  # it is picture 5's turn
    assert again.wanted(4) == [5, 6, 7, 0]
    again.done[3] = Slowly().shots([3])[0]
    seen = again.at(0.1)
    assert seen  # an older one, until it is drawn
    picture, pixels = seen
    assert (picture.number, pixels.max(), picture.count(FOUND)) == (3, 3, 1)
    assert picture.age_s == pytest.approx(0.04)

    camera = Slowly()
    again = Again(take, lambda: camera)
    again.worker.join()
    assert sorted(again.done) == list(range(8)) and camera.asked[-1] == [6, 7]


def test_how_fast_it_turns_is_known_from_its_attitudes():
    angle = 0.5 * np.arange(20) * 0.01 * 3.0  # half of it, at 3 rad/s of yaw
    nothing = np.zeros(20)
    attitude = np.column_stack((np.cos(angle), nothing, nothing, np.sin(angle)))
    assert turning(attitude, 0.01)[1:-1] == pytest.approx(np.tile([0, 0, 3.0], (18, 1)), abs=1e-3)
