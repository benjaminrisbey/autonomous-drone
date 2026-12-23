"""Reading a real drone's settings, and refusing one that the pilot can't fly."""

import re
from dataclasses import replace

import pytest
from test_rates import DIFF

from air65 import preflight, remote
from air65.params import AIR65, FACTORY_TUNE, RACING_II_TUNE
from air65.paths import SAVED
from air65.preflight import complaints
from air65.rates import to_paste
from air65.settings import Settings
from air65.train_circuit import Raced, _lesson, _parser, tuned

# The rest of what an Air65 II Racing's listing says that has to do with flying.
LISTED = DIFF.replace(
    "set dshot_idle_value = 0", "set dshot_idle_value = 0\nset yaw_motors_reversed = ON"
).replace(
    "set p_pitch = 49",
    """set i_roll = 63
set d_roll = 33
set f_roll = 47
set p_pitch = 49
set i_pitch = 70
set d_pitch = 36
set f_pitch = 52
set i_yaw = 63
set f_yaw = 47
set d_min_roll = 31
set d_min_pitch = 33
set dyn_idle_min_rpm = 30
set tpa_rate = 60
set tpa_breakpoint = 1210""",
)


def pasted(diff: str, lines: list[str]) -> str:
    """What `diff all` prints after these lines went into the command line. Betaflight prints the
    general lines first, then every profile, then which one is in use."""
    general = [x for x in lines if x.startswith(("adjrange", "feature"))]
    diff = diff.replace("# master", "\n".join([*general, "", "# master"]))
    current = None
    for line in lines:
        if line.startswith("rateprofile"):
            current = line
        elif line.startswith("set "):
            at = diff.index(f"\n{current}\n") + len(current) + 2
            diff = diff[:at] + line + "\n" + diff[at:]
    return diff


READY = pasted(LISTED, [*to_paste(Settings.read(LISTED)), "feature TELEMETRY"])


def test_reads_the_racing_ii_as_the_simulator_has_it():
    read = Settings.read(LISTED).controller()
    for name in ("kp", "ki", "kd", "kf", "tpa_rate", "tpa_breakpoint", "output_limit", "props_out"):
        assert getattr(read, name) == pytest.approx(getattr(RACING_II_TUNE, name)), name
    # 3,000 turns a minute takes little.
    assert 0.01 < read.motor_idle < 0.02


def test_what_isnt_listed_is_betaflights_default():
    bare = re.sub(r"\nset .*", "", LISTED)
    read = Settings.read(bare).controller()
    assert read.kp[0] == pytest.approx(45 * 0.032029e-3)
    assert read.ki[2] == pytest.approx(2.5 * 80 * 0.244381e-3)
    assert read.kd == pytest.approx((35 * 0.000529e-3, 40 * 0.000529e-3, 0.0))
    assert (read.tpa_rate, read.tpa_breakpoint) == pytest.approx((0.65, 0.35))
    assert read.motor_idle == pytest.approx(0.055)
    assert not read.props_out
    assert read.gyro_cutoff_hz == FACTORY_TUNE.gyro_cutoff_hz


def test_only_the_profile_in_use_counts():
    other = LISTED.replace(
        "rateprofile 0\n\n# rate", "profile 1\n\nset p_roll = 99\n\nrateprofile 0\n\n# rate", 1
    )
    first = other.replace(
        "# restore original rate", "# restore\nprofile 0\n\n# restore original rate"
    )
    second = first.replace("# restore\nprofile 0", "# restore\nprofile 1")
    assert Settings.read(first).controller() == Settings.read(LISTED).controller()
    assert Settings.read(second).controller().kp[0] == pytest.approx(99 * 0.032029e-3)


@pytest.mark.parametrize("text", ["", "set p_roll = 45", "defaults nosave"])
def test_half_a_listing_is_refused(text):
    with pytest.raises(ValueError, match="diff all"):
        Settings.read(text)


def test_training_can_take_a_drones_own_settings(tmp_path):
    path = tmp_path / "my-drone.txt"
    path.write_text(LISTED)
    lesson = _lesson(_parser().parse_args(["--tune", str(path), "--camera-deg", "35"]))
    assert tuned(lesson.tune).controller == Settings.read(LISTED).controller()
    assert tuned(lesson.tune).quad == AIR65.quad
    assert lesson.conditions.camera_deg == 35
    with pytest.raises(SystemExit):
        _parser().parse_args(["--tune", "no-such-drone"])


def test_a_drone_that_is_ready_gets_no_complaints():
    assert complaints(Settings.read(READY)) == []


def test_a_new_one_is_told_what_is_missing():
    wrong = complaints(Settings.read(LISTED))
    assert len(wrong) == 2
    assert "air65.rates" in wrong[0]
    assert "TELEMETRY" in wrong[1]


@pytest.mark.parametrize(
    "old, new, says",
    [
        ("4.5.3", "2025.12.1", "2025.12.1"),
        ("aux 0 0 0 1700 2100", "aux 0 0 0 900 1300", "AUX1"),
        ("aux 0 0 0 1700 2100", "aux 0 0 3 1700 2100", "AUX1"),
        ("aux 1 1 1 900 1300", "aux 1 1 1 1700 2100", "Angle"),
        ("aux 2 2 1 1300 1700", "aux 2 2 2 900 1300", "Horizon"),
        ("aux 4 35 2 1700 2100", "aux 4 35 2 900 1100", "Flip Over"),
        ("aux 3 13 3 1700 2100", "aux 3 36 3 1700 2100", "Prearm"),
        ("adjrange 0 0 4 900 2100 12 4", "adjrange 0 0 5 900 2100 12 5", "turn rates"),
        ("set roll_srate = 67", "set roll_srate = 60", "rate profile 3"),
        ("feature TELEMETRY", "feature -TELEMETRY", "telemetry"),
        ("# master", "map TAER1234\n\n# master", "TAER1234"),
        ("# master", "# master\nset failsafe_procedure = GPS-RESCUE", "failsafe_procedure"),
        ("set tpa_rate = 60", "set tpa_mode = PD", "tpa_mode"),
    ],
)
def test_what_the_pilot_cant_fly_with_is_said(old, new, says):
    assert old in READY
    [wrong] = complaints(Settings.read(READY.replace(old, new)))
    assert says in wrong


def setup_with(settings) -> remote.Setup:
    source = remote.Source("", late_s=0.02)
    return remote.Setup(source, "", 0, remote.Lens(), remote.Room(), None, settings)


def test_the_flight_program_refuses(tmp_path, monkeypatch):
    asked = []

    def rehearsal(_settings, _policy, circuit, laps, late_s, camera_deg):
        asked.append((circuit, laps, late_s, camera_deg))
        return "too few"

    monkeypatch.setattr(preflight, "rehearse", rehearsal)
    path = tmp_path / "my-drone.txt"
    flight = SAVED / "pipes.pt", "track1", 3
    with pytest.raises(SystemExit, match="Say in the setup file"):
        remote.check_fit(setup_with(None), *flight)
    path.write_text(LISTED)
    with pytest.raises(SystemExit, match="TELEMETRY"):
        remote.check_fit(setup_with(path), *flight)
    assert not asked  # no need to rehearse that
    path.write_text(READY)
    with pytest.raises(SystemExit, match="too few"):
        remote.check_fit(setup_with(path), *flight)
    assert asked == [("track1", 3, pytest.approx(0.02 + 1 / 59.94), 32.0)]


def test_a_rehearsal_counts_who_gets_round(monkeypatch):
    """The saved pipe pilot gets some of these drones round one lap. Without gains, none."""
    monkeypatch.setattr(preflight, "REHEARSALS", 16)
    settings, policy = Settings.read(READY), SAVED / "pipes.pt"
    limp = Settings.read(re.sub(r"set (p|i|d|f|d_min)_(\w+) = \d+", r"set \1_\2 = 0", READY))
    assert "only 0 of 16" in preflight.rehearse(limp, policy, "track1", 1, 0.04, 32.0)
    monkeypatch.setattr(preflight, "ENOUGH", 1 / 16)
    assert preflight.rehearse(settings, policy, "track1", 1, 0.04, 32.0) is None


def test_steeper_camera_reaches_the_rehearsal(monkeypatch):
    seen = {}

    def flown(*args, drone, **_more):
        seen.update(conditions=args[4], drone=drone)
        return replace(RACED, finished=48)

    monkeypatch.setattr(preflight, "test", flown)
    policy = SAVED / "pipes.pt"
    assert preflight.rehearse(Settings.read(READY), policy, "track1", 3, 0.052, 35.0) is None
    assert seen["conditions"].video_frames == (5, 5)
    assert seen["conditions"].camera_deg == 35
    assert seen["drone"].controller == Settings.read(READY).controller()


RACED = Raced("track1", 60, 3, 0, 0.0, 0.0, 0.0, 0.0)
