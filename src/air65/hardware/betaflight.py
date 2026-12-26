"""How the Air65's flight controller, which runs Betaflight, takes stick commands and switches.

Both directions are here: what to send, and what Betaflight makes of it, for the stand-ins. The
switches are as BETAFPV sets them up, from the settings of a new Air65 that Oscar Liang published
(intofpv.com/t-cli-dump-for-betafpv-air65-1s-65mm-whoop). Look at the Modes tab of the drone at hand
before its first flight: a drone that thinks it should level itself can't be flown by this pilot.
Nothing here needs torch.
"""

import math
from dataclasses import dataclass

from . import crsf

LOW_US, MIDDLE_US, HIGH_US = 1000.0, 1500.0, 2000.0
THROTTLE_FROM_US = 1050.0  # min_check: Betaflight takes all below this as no throttle
ON_US = 1700.0  # what BETAFPV's switches count as on

# Places in the list of channels, which is Betaflight's usual AETR order.
ROLL, PITCH, THROTTLE, YAW, ARM, MODE = range(6)
RATES = 8  # AUX5, which BETAFPV leaves free. rates.py gives it the job of choosing the rates.
COMPUTERS_PROFILE = 2  # the rate profile that it then chooses, counted from 0

Sticks = tuple[float, float, float, float]  # roll, pitch, yaw, throttle, as in controller.py
CENTRED: Sticks = (0.0, 0.0, 0.0, 0.0)


def channels(sticks: Sticks, armed: bool) -> list[int]:
    """The sixteen channels for these sticks. They always ask for acro and the computer's rates.
    Raises ValueError for sticks that aren't numbers, which would come out as full throttle."""
    if not fit_to_send(sticks):
        raise ValueError(f"these are no sticks: {sticks}")
    us = [LOW_US] * crsf.CHANNEL_COUNT
    roll, pitch, yaw, throttle = sticks
    for place, value in ((ROLL, roll), (PITCH, pitch), (YAW, yaw)):
        us[place] = MIDDLE_US + 500.0 * max(-1.0, min(1.0, value))
    # None at all, and not the last bit below min_check, or Betaflight may refuse to arm.
    throttle = max(0.0, min(1.0, throttle))
    if throttle > 0:
        us[THROTTLE] = THROTTLE_FROM_US + (HIGH_US - THROTTLE_FROM_US) * throttle
    us[ARM] = HIGH_US if armed else LOW_US
    us[MODE] = us[RATES] = HIGH_US
    return [crsf.channel(v) for v in us]


def fit_to_send(sticks: Sticks) -> bool:
    return all(math.isfinite(v) for v in sticks)


@dataclass
class Receiver:
    """What Betaflight does with the channels it receives: a stand-in for the real one."""

    armed: bool = False
    may_arm: bool = False  # only once it has seen the arm switch off
    sticks: Sticks = CENTRED
    acro: bool = False
    rate_profile: int = 0  # as rates.py sets it up

    def take(self, values: list[int]) -> None:
        us = [crsf.microseconds(v) for v in values]
        roll, pitch, yaw = (
            max(-1.0, min(1.0, (us[i] - MIDDLE_US) / 500.0)) for i in (ROLL, PITCH, YAW)
        )
        throttle = (min(HIGH_US, max(THROTTLE_FROM_US, us[THROTTLE])) - THROTTLE_FROM_US) / (
            HIGH_US - THROTTLE_FROM_US
        )
        self.sticks = (roll, pitch, yaw, throttle)
        self.acro = us[MODE] >= ON_US
        self.rate_profile = max(0, min(2, int((us[RATES] - 900) // 400)))
        if us[ARM] < ON_US:
            self.armed, self.may_arm = False, True
        elif not self.armed:
            # Switching it on with the throttle up doesn't count, not even once that is down.
            self.armed = self.may_arm and throttle == 0.0
            self.may_arm = False

    @property
    def mode(self) -> str:
        """As it says in its telemetry."""
        return ("AIR" if self.acro else "STAB") + ("" if self.armed else "*")
