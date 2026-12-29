"""What several tests use: files of the checkout, a drone's own listing, a small room, a short
video, pictures with their marks, and a way to say that something is there."""

import subprocess
from pathlib import Path

import numpy as np
import torch

from air65.hardware.rates import to_paste
from air65.hardware.settings import Settings
from air65.training.labels import Labels
from air65.vision.camera import HEIGHT, WIDTH
from air65.vision.render import Corners

# The checkout, for what is in it besides the package.
ROOT = Path(__file__).parents[1]
EXAMPLE_SETUP = ROOT / "real.example.toml"
FETCH_TAKES_S = 2.0  # from asking a cluster's queue until all of its files are here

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

# The rest of what an Air65 II Racing's listing says that has to do with flying.
LISTED = DIFF.replace(
    "set dshot_idle_value = 0",
    "set dshot_idle_value = 0\nset dshot_bidir = ON\nset yaw_motors_reversed = ON",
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

# The same of one that was bought in December 2026, with a newer Betaflight.
LISTED_2026 = """# diff all

# version
# Betaflight / STM32G47X (G473) 2026.6.0-alpha May 15 2026 / 06:14:55 (e92c10887) MSP API: 1.48
# config rev: 6703db5

# start the command batch
batch start

# reset configuration to default settings
defaults nosave

board_name BETAFPVG473_V2
manufacturer_id BEFH
signature

# feature
feature OSD

# aux
aux 0 0 0 1700 2100 0 0
aux 1 1 1 900 1300 0 0
aux 2 2 1 1300 1700 0 0
aux 3 13 3 1700 2100 0 0
aux 4 35 2 1700 2100 0 0

# master
set dyn_notch_count = 1
set dshot_bidir = ON
set motor_pwm_protocol = DSHOT300
set yaw_motors_reversed = ON
set small_angle = 180
set vtx_band = 5
set vtx_channel = 1
set vtx_power = 1
set vtx_freq = 5658

profile 0

# profile 0
set profile_name = GF 1207
set anti_gravity_gain = 60
set p_pitch = 39
set i_pitch = 57
set d_pitch = 28
set f_pitch = 47
set p_roll = 38
set i_roll = 54
set d_roll = 26
set f_roll = 45
set p_yaw = 38
set i_yaw = 54
set f_yaw = 45
set d_max_roll = 29
set d_max_pitch = 31
set dyn_idle_min_rpm = 30
set tpa_rate = 60
set tpa_breakpoint = 1210

profile 1

profile 2

profile 3

# restore original profile selection
profile 0

rateprofile 0

# rateprofile 0
set roll_srate = 58
set pitch_srate = 58
set yaw_srate = 50

rateprofile 1

rateprofile 2

rateprofile 3

battery_profile 0

# battery_profile 0
set vbat_max_cell_voltage = 440
set vbat_warning_cell_voltage = 345

battery_profile 1

battery_profile 2

# restore original rateprofile selection
rateprofile 0

# restore original battery_profile selection
battery_profile 0

# save configuration
save
"""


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
            assert current, "a `set` line belongs to the rate profile that is named before it"
            at = diff.index(f"\n{current}\n") + len(current) + 2
            diff = diff[:at] + line + "\n" + diff[at:]
    return diff


READY = pasted(LISTED, [*to_paste(Settings.read(LISTED)), "feature TELEMETRY"])

FRAMES = 30


def recording(path: Path, fields: str) -> Path:
    """One second as a capture stick would give it. Each field is a little brighter than the one
    before it, and redder on its right side."""
    frames = np.zeros((FRAMES, 480, 720, 3), np.uint8)
    older = 0 if fields == "tff" else 1
    for i in range(FRAMES):
        for half, first_line in enumerate((older, 1 - older)):
            lines = frames[i, first_line::2]
            lines[:] = 20 + 3 * (2 * i + half)
            lines[:, 360:, 0] += 40
    making = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    making += [
        "-s",
        "720x480",
        "-r",
        str(FRAMES),
        "-i",
        "-",
        "-c:v",
        "rawvideo",
        "-pix_fmt",
        "yuyv422",
    ]
    subprocess.run([*making, str(path)], input=frames.tobytes(), check=True)
    return path


def some_labels(n: int, joints: int) -> Labels:
    """So many black pictures as from a real video, each with so many joints marked in it."""
    random = torch.Generator().manual_seed(joints)
    spot = torch.rand(n, joints, 1, 2, generator=random) * 200 + 20
    corners = Corners(
        spot,
        torch.ones(n, joints, 1, dtype=torch.bool),
        spot[:, :, 0],
        torch.full((n, joints), 5.0),
        torch.full((n, joints), 2.0),
        torch.ones(n, joints, dtype=torch.bool),
    )
    pictures = torch.zeros(n, 3, HEIGHT, WIDTH, dtype=torch.uint8)
    for i in range(n):  # a bright pixel where the first joint is
        x, y = spot[i, 0, 0].long().tolist()
        pictures[i, :, y, x] = 255
    return Labels(pictures, corners, torch.arange(n) * 6, 6 * n)


def there[T](value: T | None) -> T:
    """What a test takes to be there. The test fails here if it is not, and not a line later with
    an error of Python's."""
    assert value is not None, "there is nothing where the test takes something to be"
    return value


def whole_minutes(now: float, seconds: float) -> float:
    """So many seconds from now as the clock's minutes count them: from this one to that one."""
    return (now + seconds) // 60 * 60 - now // 60 * 60
