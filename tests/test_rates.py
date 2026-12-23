"""The rate profile for flights by computer."""

import pytest
import torch

from air65 import betaflight, crsf
from air65.betaflight import CENTRED, COMPUTERS_PROFILE, RATES
from air65.params import AIR65, FACTORY_TUNE
from air65.paths import SAVED
from air65.radio import Order, Transmitter
from air65.rates import COMPUTER, RACING_II, as_flown, to_paste
from air65.remote import RemotePilot, fly, put_down
from air65.settings import Settings
from air65.sim import Sim
from air65.stand_in import SimulatedAir65, practice_track

STICKS = (0.25, -0.5, 1.0, 0.4)
HAND_LINES = """set rates_type = BETAFLIGHT
set roll_rc_rate = 110
set pitch_rc_rate = 100
set yaw_rc_rate = 110
set roll_expo = 3
set pitch_expo = 3
set roll_srate = 65
set pitch_srate = 70
set yaw_srate = 60"""
# The parts that matter of what an Air65 II Racing prints.
DIFF = f"""# diff all

# version
# Betaflight / STM32G47X (SG47) 4.5.3 Jan  1 2025 / 00:00:00 (0000000) MSP API: 1.46

# start the command batch
batch start

# reset configuration to default settings
defaults nosave

# aux
aux 0 0 0 1700 2100 0 0
aux 1 1 1 900 1300 0 0
aux 2 2 1 1300 1700 0 0
aux 3 13 3 1700 2100 0 0
aux 4 35 2 1700 2100 0 0

# master
set dshot_idle_value = 0

profile 0

# profile 0
set p_pitch = 49

rateprofile 0

# rateprofile 0
{HAND_LINES}

rateprofile 1

rateprofile 2

rateprofile 3

# restore original rateprofile selection
rateprofile 0

# save configuration
save
"""


def test_the_computers_rates_are_what_the_policies_learned_with():
    controller = Sim(AIR65, 1).controller
    for i in range(-20, 21):
        [asked] = controller.rates_for(torch.full((1, 3), i / 20)).tolist()
        assert [COMPUTER.dps(i / 20, axis) for axis in range(3)] == pytest.approx(asked, abs=1e-3)
    for name in ("max_rate_dps", "center_dps", "expo"):
        assert getattr(FACTORY_TUNE, name) == getattr(AIR65.controller, name)


def test_the_racing_drones_own_rates():
    full = [RACING_II.dps(1.0, axis) for axis in range(3)]
    assert full == pytest.approx([220 / 0.35, 200 / 0.3, 220 / 0.4])
    # Half stick, worked out by hand: 0.5 * (0.97 + 0.03 / 8) = 0.486875.
    assert RACING_II.dps(-0.5, 0) == pytest.approx(-220 * 0.486875 / 0.675)
    assert RACING_II.dps(0.5, 2) == pytest.approx(110 / 0.7)
    assert all(COMPUTER.dps(1.0, axis) >= full[axis] for axis in range(3))


def test_sticks_that_turn_the_simulator_as_fast():
    assert as_flown(STICKS, COMPUTERS_PROFILE) == STICKS
    flown = as_flown(STICKS, 0)
    assert flown[3] == STICKS[3]
    for axis in range(3):
        wanted = RACING_II.dps(STICKS[axis], axis)
        assert COMPUTER.dps(flown[axis], axis) == pytest.approx(wanted, abs=0.01)


def test_the_computer_always_asks_for_its_own_profile():
    sender, drone = Transmitter(0.0), betaflight.Receiver()
    assert drone.rate_profile == 0
    for i in range(300):  # before the motors start, in flight, and after
        now = i * 0.01
        order = Order(now, fly=i > 20, stop=i > 250, sticks=STICKS)
        drone.take(sender.channels(now, order))
        assert drone.rate_profile == COMPUTERS_PROFILE


@pytest.mark.parametrize(
    ("us", "profile"), [(988, 0), (1000, 0), (1290, 0), (1310, 1), (1500, 1), (1710, 2), (2012, 2)]
)
def test_which_profile_a_channel_chooses(us, profile):
    values = betaflight.channels(CENTRED, armed=False)
    values[RATES] = crsf.channel(us)
    drone = betaflight.Receiver()
    drone.take(values)
    assert drone.rate_profile == profile


def test_what_to_paste():
    assert (
        "\n".join(to_paste(Settings.read(DIFF)))
        == f"""rateprofile 1
{HAND_LINES}
rateprofile 2
set rates_type = ACTUAL
set roll_rc_rate = 7
set pitch_rc_rate = 7
set yaw_rc_rate = 7
set roll_srate = 67
set pitch_srate = 67
set yaw_srate = 67
set roll_expo = 0
set pitch_expo = 0
set yaw_expo = 0
set thr_mid = 50
set thr_expo = 0
set throttle_limit_type = OFF
adjrange 0 0 4 900 2100 12 4
rateprofile 0
save"""
    )


def test_it_makes_room_beside_other_adjustments():
    busy = DIFF.replace("# master", "adjrange 0 0 5 900 2100 1 6 0 0\n\n# master")
    assert "adjrange 1 0 4 900 2100 12 4" in to_paste(Settings.read(busy))
    unused = DIFF.replace("# master", "vtx 0 4 0 0 0 900 900\n\n# master")
    assert to_paste(Settings.read(unused)) == to_paste(Settings.read(DIFF))
    assert to_paste(Settings.read(DIFF.replace("4.5.3", "4.6.0")))[0].endswith("this is 4.6.0")


@pytest.mark.parametrize(
    ("old", "new", "complaint"),
    [
        ("defaults nosave", "", "isn't all"),
        ("aux 4 35 2", "aux 4 35 4", "AUX5 already"),
        ("# master", "adjrange 0 0 5 900 2100 1 4", "AUX5 already"),
        ("# master", "vtx 0 4 0 0 1 900 1300", "AUX5 already"),
        ("# master", "adjrange 0 0 6 900 2100 12 6", "already chooses"),
        ("rateprofile 1\n", "rateprofile 1\nset roll_srate = 80\n", "profile 2 isn't empty"),
        ("rateprofile 2\n", "rateprofile 2\nset roll_srate = 80\n", "profile 3 isn't empty"),
        ("selection\nrateprofile 0", "selection\nrateprofile 1", "flies with rate profile 2"),
    ],
)
def test_it_refuses_what_it_doesnt_understand(old, new, complaint):
    assert old in DIFF
    with pytest.raises(ValueError, match=complaint):
        to_paste(Settings.read(DIFF.replace(old, new)))


@pytest.mark.parametrize("has_it", [True, False], ids=["with the profile", "without"])
def test_a_flight_with_and_without_the_profile(has_it, monkeypatch):
    """What the pilot asks for is what it gets only with the profile."""
    race = put_down(practice_track(0, "cpu"), "cpu")
    aircraft = SimulatedAir65(race, has_computers_rates=has_it)
    pilot = RemotePilot(race, SAVED / "seeing.pt", 1, aircraft.late_s)
    step, off = aircraft.race.step, []

    def watched(sticks):
        if aircraft.board.armed:
            asked = COMPUTER if has_it else RACING_II
            off.append(
                max(
                    abs(COMPUTER.dps(sticks[0, axis].item(), axis) - asked.dps(stick, axis))
                    for axis, stick in enumerate(aircraft.board.sticks[:3])
                )
            )
        return step(sticks)

    monkeypatch.setattr(aircraft.race, "step", watched)
    fly(aircraft, pilot, asked_to_stop=lambda: aircraft.now() > 3)
    assert aircraft.board.rate_profile == COMPUTERS_PROFILE
    assert len(off) > 150
    assert max(off) < 0.1  # degrees a second


def test_the_racing_drone_turns_faster_round_the_middle_and_slower_further_out():
    for axis in range(3):
        assert RACING_II.dps(0.1, axis) > 1.4 * COMPUTER.dps(0.1, axis)
        assert RACING_II.dps(0.8, axis) < 0.9 * COMPUTER.dps(0.8, axis)
