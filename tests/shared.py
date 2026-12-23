"""What several tests use: files of the checkout, a drone's own listing, and a small room."""

from pathlib import Path

from air65.tracks.course import Room

# The checkout, for what is in it besides the package.
ROOT = Path(__file__).parents[1]
EXAMPLE_SETUP = ROOT / "real.example.toml"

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

# Two gates, and a room they only just fit in.
TWO_GATES = (0.0, -1.0, 0.8, 0.0), (0.0, 1.0, 0.8, 180.0)
SMALL_ROOM = Room(5.0, 4.0, 2.5, clearance_m=1.0)
