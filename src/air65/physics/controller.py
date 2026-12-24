"""The flight controller's acro mode, in batches: sticks and gyro in, motor commands out.

A port of drone-project's flight_core (stick_shaper, rate_controller, pid, filter, mixer; MIT).
It is written from flight_core and not from Betaflight, but follows the same design. Left out:
angle mode, arming, failsafe, gyro calibration and runaway take-off prevention.

Sticks are (roll, pitch, yaw, throttle): -1 to 1, throttle 0 to 1. Pitch forward is +1.
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from .params import ControllerParams

# Per motor: 1 rear right, 2 front right, 3 rear left, 4 front left.
FORWARD = (-1.0, 1.0, -1.0, 1.0)
RIGHT = (1.0, 1.0, -1.0, -1.0)
_PROPS_IN = (1.0, -1.0, -1.0, 1.0)  # +1 clockwise from above


def spin(cfg: ControllerParams) -> tuple[float, ...]:
    """Which way each motor turns: +1 is clockwise from above."""
    return tuple(-s for s in _PROPS_IN) if cfg.props_out else _PROPS_IN


RELAX_THRESHOLD_DPS = 40.0
PT3_CORRECTION = 1.961459
STICK_CUTOFF_MIN_HZ = 15.0

# Feedforward: Betaflight's defaults, as flight_core has them.
STICK_UNITS = 500.0
JITTER_FACTOR = 7.0
SPEED_SMOOTHING_S = (1.0 / 250.0) * 0.65 / (1.0 - 0.65)
BOOST = 0.015
MAX_RATE_LIMIT_PER_S = 90.0
YAW_HOLD_GAIN_PER_S = 15.0
YAW_HOLD_TIME_S = 0.1


def _lowpass_gain(cutoff_hz: float, dt: float) -> float:
    if cutoff_hz <= 0.0:
        return 1.0
    return 1.0 - math.exp(-dt * 2.0 * math.pi * cutoff_hz)


class RateController:
    """n flight controllers, each stepped every dt seconds and sent sticks every stick_dt."""

    def __init__(
        self,
        cfg: ControllerParams,
        n: int,
        dt: float,
        stick_dt: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg, self.n, self.dt, self.stick_dt = cfg, n, dt, stick_dt

        def vec(values: Sequence[float]) -> Tensor:
            return torch.tensor(values, device=device, dtype=dtype)

        self.kp, self.ki, self.kd, self.kf = map(vec, (cfg.kp, cfg.ki, cfg.kd, cfg.kf))
        self.i_limit, self.output_limit = vec(cfg.i_limit), vec(cfg.output_limit)
        self.max_rate, self.center, self.expo = map(
            vec, (cfg.max_rate_dps, cfg.center_dps, cfg.expo)
        )
        self.demand_sign = vec((1.0, -1.0, 1.0))  # pitch forward asks for nose down
        self.roll_row = -vec(RIGHT)
        self.pitch_row = vec(FORWARD)
        self.yaw_row = -vec(spin(cfg))

        frames_hz = 1.0 / stick_dt
        cutoff = max(frames_hz * 1.5 / (1.0 + cfg.stick_smoothing_factor / 10), STICK_CUTOFF_MIN_HZ)
        self.k_stick = _lowpass_gain(cutoff * PT3_CORRECTION, dt)
        self.k_gyro = _lowpass_gain(cfg.gyro_cutoff_hz, dt)
        self.k_d = _lowpass_gain(cfg.d_cutoff_hz, dt)
        self.k_relax = _lowpass_gain(cfg.iterm_relax_cutoff_hz, dt)
        self.k_speed = stick_dt / (stick_dt + SPEED_SMOOTHING_S)
        self.k_yaw_hold = stick_dt / (stick_dt + YAW_HOLD_TIME_S)

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(n, *shape, device=device, dtype=dtype)

        # What the loop is aiming for: three rates and the throttle, then their smoothing.
        self.target = zeros(4)
        self.stick_lpf = zeros(3, 4)
        self.feedforward = zeros(3)
        self.ff_lpf = zeros(3, 3)
        # Feedforward's memory of the last reading.
        self.last_stick = zeros(3)
        self.last_move = zeros(3)
        self.last_setpoint = zeros(3)
        self.speed = zeros(3)
        self.speed_change = zeros(3)
        self.yaw_hold = zeros()
        self.last_ff = zeros(3)
        # The rate loop.
        self.gyro = zeros(3)
        self.integral = zeros(3)
        self.last_measured = zeros(3)
        self.d_lpf = zeros(3)
        self.relax_lpf = zeros(2)

    STATE = (
        "target",
        "stick_lpf",
        "feedforward",
        "ff_lpf",
        "last_stick",
        "last_move",
        "last_setpoint",
        "speed",
        "speed_change",
        "yaw_hold",
        "last_ff",
        "gyro",
        "integral",
        "last_measured",
        "d_lpf",
        "relax_lpf",
    )

    def reset(self, mask: Tensor) -> None:
        """Starts the drones in `mask` afresh: sticks centred, throttle down, not turning."""
        for name in self.STATE:
            value = getattr(self, name)
            m = mask.view(-1, *([1] * (value.dim() - 1)))
            setattr(self, name, torch.where(m, torch.zeros_like(value), value))

    def rates_for(self, demand: Tensor) -> Tensor:
        """Stick demand (body axes, -1 to 1) to degrees a second: Betaflight's Actual rates."""
        x = demand.clamp(-1.0, 1.0)
        curve = x.abs() * (x**5 * self.expo + x * (1.0 - self.expo))
        return x * self.center + (self.max_rate - self.center).clamp(min=0.0) * curve

    def take_sticks(self, sticks: Tensor) -> None:
        """A new reading from the radio. Call every stick_dt seconds, before that time's steps."""
        demand = sticks[:, :3] * self.demand_sign
        setpoint = self.rates_for(demand)
        self.target = torch.cat((setpoint, sticks[:, 3:]), -1)

        hz = 1.0 / self.stick_dt
        move = (demand - self.last_stick).abs() * STICK_UNITS
        setpoint_move = setpoint - self.last_setpoint
        jitter = (((move + self.last_move) * 0.5 + 1.0) / (1.0 + JITTER_FACTOR)).clamp(max=1.0)
        speed = self.speed + self.k_speed * (setpoint_move * hz - self.speed)
        self.speed_change = self.speed_change + self.k_speed * (
            (speed - self.speed) - self.speed_change
        )
        self.last_stick, self.last_move, self.last_setpoint = demand, move, setpoint
        self.speed = speed

        tilt = (speed + self.speed_change * hz * BOOST)[:, :2] * jitter[:, :2]
        full = torch.maximum(self.max_rate, self.center)[:2]
        room = ((full - setpoint[:, :2].abs()) * MAX_RATE_LIMIT_PER_S).clamp(min=0.0)
        limited = torch.maximum(torch.minimum(tilt, room), -room)
        tilt = torch.where(tilt * setpoint[:, :2] > 0.0, limited, tilt)

        self.yaw_hold = self.yaw_hold + self.k_yaw_hold * (setpoint[:, 2] - self.yaw_hold)
        yaw = speed[:, 2] * jitter[:, 2] + YAW_HOLD_GAIN_PER_S * (setpoint[:, 2] - self.yaw_hold)

        feedforward = torch.cat((tilt, yaw[:, None]), -1)
        self.feedforward = 0.5 * (feedforward + self.last_ff)
        self.last_ff = feedforward

    def step(self, gyro_dps: Tensor) -> Tensor:
        """One loop: true body rates in degrees a second in, four motor commands (0 to 1) out."""
        cfg, dt = self.cfg, self.dt
        self.gyro = self.gyro + self.k_gyro * (gyro_dps - self.gyro)

        self.stick_lpf, smoothed = self._pt3(self.stick_lpf, self.target)
        self.ff_lpf, setpoint_rate = self._pt3(self.ff_lpf, self.feedforward)
        setpoint, throttle = smoothed[:, :3], smoothed[:, 3]

        # I-term relax: roll and pitch only.
        self.relax_lpf = self.relax_lpf + self.k_relax * (setpoint[:, :2] - self.relax_lpf)
        if cfg.iterm_relax_cutoff_hz > 0.0:
            moved = (setpoint[:, :2] - self.relax_lpf).abs()
            share = (1.0 - moved / RELAX_THRESHOLD_DPS).clamp(min=0.0)
        else:
            share = torch.ones_like(self.relax_lpf)
        share = torch.cat((share, torch.ones_like(share[:, :1])), -1)
        share = share * (throttle >= cfg.i_throttle_min)[:, None]

        past = (throttle.clamp(0.0, 1.0) - cfg.tpa_breakpoint).clamp(min=0.0)
        d_scale = 1.0 - cfg.tpa_rate * past / (1.0 - cfg.tpa_breakpoint)

        error = setpoint - self.gyro
        self.integral = torch.clamp(
            self.integral + self.ki * error * dt * share, -self.i_limit, self.i_limit
        )
        d_raw = -self.kd * (self.gyro - self.last_measured) / dt
        self.d_lpf = self.d_lpf + self.k_d * (d_raw - self.d_lpf)
        self.last_measured = self.gyro

        demand = (
            self.kp * error
            + self.integral
            + self.d_lpf * d_scale[:, None]
            + self.kf * setpoint_rate
        )
        return self.mix(torch.clamp(demand, -self.output_limit, self.output_limit), throttle)

    def _pt3(self, stages: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        out = []
        for i in range(3):
            value = stages[:, i] + self.k_stick * (value - stages[:, i])
            out.append(value)
        return torch.stack(out, 1), value

    def mix(self, demand: Tensor, throttle: Tensor) -> Tensor:
        """Roll and pitch come first, then yaw, then throttle, when a motor has no room left."""
        idle = self.cfg.motor_idle
        room = 1.0 - idle
        diff = demand[:, :1] * self.roll_row + demand[:, 1:2] * self.pitch_row
        spread = diff.amax(-1, keepdim=True) - diff.amin(-1, keepdim=True)
        diff = diff * (room / spread.clamp(min=room))

        yaw = demand[:, 2:3]
        push = torch.where(yaw < 0.0, -self.yaw_row, self.yaw_row)  # +1: this yaw speeds it up
        highest = diff.masked_fill(push < 0.0, -torch.inf).amax(-1, keepdim=True)
        lowest = diff.masked_fill(push > 0.0, torch.inf).amin(-1, keepdim=True)
        yaw_room = (room - (highest - lowest)).clamp(min=0.0) / 2.0
        diff = diff + push * torch.minimum(yaw.abs(), yaw_room)

        low = idle - diff.amin(-1)
        high = torch.maximum(low, 1.0 - diff.amax(-1))
        base = torch.minimum(torch.maximum(throttle, low), high)
        return (base[:, None] + diff).clamp(idle, 1.0)
