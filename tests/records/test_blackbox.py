"""Reading the blackbox files of Betaflight."""

from pathlib import Path

import numpy as np
import pytest

from air65.records import blackbox
from betaflight_writer import FIELDS, LEAST, NAMES, OFF, OVER, SLOW, headers, packed, uneven


def a_flight(count: int = 200, seed: int = 0) -> np.ndarray:
    """Numbers that move as differently as the ways to pack them allow for."""
    random = np.random.default_rng(seed)
    rows = np.zeros((count, len(FIELDS)), dtype=int)
    for i, name in enumerate(NAMES):
        size = 10.0 ** random.uniform(0, 3.5, count)
        rows[:, i] = (random.normal(size=count) * size).astype(int)
        if name.startswith("motor"):
            rows[:, i] = rows[:, i] % 1889 + 100  # and some below the least
        elif name.startswith(("eRPM", "rssi")) or name == "rcCommand[3]":
            rows[:, i] = abs(rows[:, i])
        elif name == "vbatLatest":
            rows[:, i] = 400 - np.arange(count) // 9
    rows[:, 0] = np.arange(count)
    rows[:, 1] = 5_000_000 + np.arange(count) * 2000 + random.integers(-9, 9, count)
    return rows


def kept(folder: Path, *flights: bytes) -> list[blackbox.Blackbox]:
    path = folder / "LOG00001.BFL"
    path.write_bytes(b"".join(flights))
    return blackbox.read(path)


def test_every_number_comes_back(tmp_path):
    rows = a_flight(2000)
    frames = packed(rows)
    whole = headers() + b"".join([*frames[:64], SLOW, *frames[64:], OFF, OVER])
    (log,) = kept(tmp_path, whole)
    assert log.damaged == 0
    for i, name in enumerate(NAMES):
        np.testing.assert_array_equal(log.columns[name], rows[:, i], err_msg=name)
    ((at, what), _) = log.events
    assert what == "motors off: the switch"
    assert at == pytest.approx(log.times[-1])


@pytest.mark.parametrize(
    "values",
    [(1, -2, 0), (-16, 15, -8), (15, -16, 7), (-128, 63, -64), (127, -1, 5), (9000, -3, 70000)],
)
def test_three_numbers_in_uneven_bits(values):
    assert blackbox.Packed(uneven(values)).three(uneven=True) == list(values)


def test_a_damaged_frame_costs_no_more_than_up_to_the_next_whole_one(tmp_path):
    rows = a_flight()
    frames = packed(rows)
    frames[40] = frames[40][:5]  # the writer was cut off
    (log,) = kept(tmp_path, headers() + b"".join(frames))
    assert log.damaged > 0
    times = set(rows[:, 1].tolist())
    known = [i for i, t in enumerate(log.columns["time"].tolist()) if t in times]
    assert len(known) == len(log.columns["time"])  # no made-up ones
    assert len(known) >= 200 - 24
    np.testing.assert_array_equal(
        log.columns["gyroADC[0]"][-136:], rows[-136:, NAMES.index("gyroADC[0]")]
    )


def test_a_file_holds_a_flight_for_each_arming(tmp_path):
    first, second = a_flight(50), a_flight(80, seed=1)
    logs = kept(tmp_path, *(headers() + b"".join(packed(rows)) + OVER for rows in (first, second)))
    assert [log.number for log in logs] == [1, 2]
    assert [len(log.times) for log in logs] == [50, 80]


def test_units_and_axes_are_those_of_the_simulator(tmp_path):
    rows = a_flight(2)
    values = {
        **{f"gyroADC[{i}]": v for i, v in enumerate((100, 200, 300))},
        **{f"setpoint[{i}]": v for i, v in enumerate((-10, 20, -30, 500))},
        "imuQuaternion[0]": 0,
        "imuQuaternion[1]": round(0x7FFF * 0.5),  # 60 degrees nose down
        "imuQuaternion[2]": 0,
        "vbatLatest": 401,
        "motor[0]": LEAST,
        "motor[1]": 2047,
        "eRPM[0]": 600,
    }
    for name, value in values.items():
        rows[:, NAMES.index(name)] = value
    (log,) = kept(tmp_path, headers() + b"".join(packed(rows)))
    assert log.rates[0].tolist() == [100, -200, -300]
    assert log.asked[0].tolist() == [-10, -20, 30]
    assert log.throttle[0] == 0.5
    assert log.motors is not None
    assert log.motors[0, :2] == pytest.approx([(LEAST - 48) / 1999, 1])
    assert log.rpm is not None
    assert log.rpm[0, 0] == 10_000
    assert log.volts is not None
    assert log.volts[0] == pytest.approx(4.01)
    assert log.attitude is not None
    np.testing.assert_allclose(log.attitude[0], [0.866, 0, -0.5, 0], atol=1e-3)


def test_what_is_no_flight_says_so(tmp_path):
    (empty,) = kept(tmp_path, headers())
    with pytest.raises(ValueError, match="no flight"):
        _ = empty.columns
    assert kept(tmp_path, b"something else") == []


def test_a_bigger_battery_and_an_older_version_are_understood(tmp_path):
    rows = a_flight(20)
    rows[:, NAMES.index("vbatLatest")] = 2450
    rows[:, NAMES.index("rcCommand[3]")] = 1600
    (log,) = kept(tmp_path, headers() + b"".join(packed(rows)))
    assert log.cells == 6
    del log.columns["setpoint[3]"]  # which older versions don't write
    assert log.throttle[0] == pytest.approx(0.6)
    assert log.asked.shape == (20, 3)
