"""The room that flights are shown in."""

import json

import numpy as np

from air65.trials.backdrop import backdrop


def test_without_a_file_there_is_light_and_no_room(tmp_path):
    room = backdrop([tmp_path])
    told = json.loads(room.told)
    assert told["name"] is None
    lights = np.frombuffer(room.numbers[: 32 * 64 * 4 * 2], "<f2")
    assert np.isfinite(lights).all()
    assert lights.max() > 0
