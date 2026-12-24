"""The numbers that describe a drone and its flight controller.

Every field of QuadParams and BatteryParams may be a float, or a tensor with one value per
simulated drone, so that training can give every drone slightly different numbers. Which it is
goes in brackets: Drone[float] is one drone, in Drone[Tensor] every number has a value for each
drone, and Drone[Value] may have either, number by number.
"""

from dataclasses import dataclass, field, fields, replace
from typing import overload

import torch
from torch import Tensor

GRAVITY = 9.80665
AIR_DENSITY = 1.225

Value = float | Tensor


@dataclass(frozen=True)
class QuadParams[V: Value]:
    mass_kg: V
    inertia_x: V  # kg m^2
    inertia_y: V
    inertia_z: V
    arm_length_m: V  # centre to each motor
    max_thrust_n: V  # one motor at rotor speed 1, in still air
    yaw_torque_per_thrust_m: V
    drag_area_x: V  # drag coefficient times area, m^2
    drag_area_y: V
    drag_area_z: V
    rotor_drag_ns_per_m: V  # props' drag against sideways motion, at hover thrust
    motor_tau_s: V
    rotor_inertia_kgm2: V
    prop_zero_thrust_speed_mps: V
    full_rotor_speed_rpm: V
    # Rotor speed settles at command ** command_exponent. 1 is the C++ simulator's model.
    command_exponent: V


@dataclass(frozen=True)
class BatteryParams[V: Value]:
    capacity_mah: V
    resistance_ohm: V  # pack, plug and wires
    # Terminal voltage at which a full command gives rotor speed 1.
    reference_v: V
    motor_full_current_a: V  # one motor at rotor speed 1
    idle_current_a: V  # electronics, camera and video transmitter


@dataclass(frozen=True)
class ControllerParams:
    """The rate loop's settings, in flight_core's units (deg/s in, mixer demand out)."""

    kp: tuple[float, float, float] = (0.00144, 0.00151, 0.00144)
    ki: tuple[float, float, float] = (0.0196, 0.0205, 0.0196)
    kd: tuple[float, float, float] = (0.000016, 0.000018, 0.0)
    kf: tuple[float, float, float] = (0.0000083, 0.0000086, 0.0000083)
    i_limit: tuple[float, float, float] = (0.4, 0.4, 0.32)
    output_limit: tuple[float, float, float] = (0.5, 0.5, 0.4)
    d_cutoff_hz: float = 50.0
    gyro_cutoff_hz: float = 60.0
    max_rate_dps: tuple[float, float, float] = (670.0, 670.0, 670.0)
    center_dps: tuple[float, float, float] = (70.0, 70.0, 70.0)
    expo: tuple[float, float, float] = (0.0, 0.0, 0.0)
    i_throttle_min: float = 0.05
    iterm_relax_cutoff_hz: float = 15.0
    tpa_rate: float = 0.65
    tpa_breakpoint: float = 0.35
    stick_smoothing_factor: float = 30.0
    motor_idle: float = 0.055
    # Betaflight's yaw_motors_reversed. Off, the front left motor turns clockwise from above, and
    # the propellers' front edges move inwards. On, all four turn the other way.
    props_out: bool = False

    def scaled(self, factor: float) -> "ControllerParams":
        """The same loop with every gain multiplied by `factor`."""
        gains = {n: tuple(factor * g for g in getattr(self, n)) for n in ("kp", "ki", "kd", "kf")}
        return replace(self, **gains)


@dataclass(frozen=True)
class Drone[V: Value]:
    quad: QuadParams[V]
    controller: ControllerParams = field(default_factory=ControllerParams)
    battery: BatteryParams[V] | None = None  # None: the supply never sags
    # Each motor's thrust as a share of max_thrust_n, in the mixer's order. None: all alike.
    motors: tuple[V, V, V, V] | None = None


@overload
def to_tensors(
    params: QuadParams[Value], n: int, device: torch.device, dtype: torch.dtype
) -> QuadParams[Tensor]: ...
@overload
def to_tensors(
    params: BatteryParams[Value], n: int, device: torch.device, dtype: torch.dtype
) -> BatteryParams[Tensor]: ...
def to_tensors(
    params: QuadParams[Value] | BatteryParams[Value],
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> QuadParams[Tensor] | BatteryParams[Tensor]:
    """Every field as a tensor of shape (n,), each with memory of its own."""
    values = {
        f.name: torch.as_tensor(getattr(params, f.name), device=device, dtype=dtype)
        .expand(n)
        .clone()
        for f in fields(params)
    }
    if isinstance(params, QuadParams):
        return QuadParams(**values)
    return BatteryParams(**values)


# drone-project's 5-inch quad: sim/core/include/sim/quad.hpp at commit 5f99a35.
FIVE_INCH = Drone(
    quad=QuadParams(
        mass_kg=0.59,
        inertia_x=0.003,
        inertia_y=0.003,
        inertia_z=0.005,
        arm_length_m=0.11,
        max_thrust_n=14.7,
        yaw_torque_per_thrust_m=0.016,
        drag_area_x=0.0065,
        drag_area_y=0.008,
        drag_area_z=0.015,
        rotor_drag_ns_per_m=0.2,
        motor_tau_s=0.030,
        rotor_inertia_kgm2=6.0e-6,
        prop_zero_thrust_speed_mps=60.0,
        full_rotor_speed_rpm=27500.0,
        command_exponent=1.0,
    )
)

# FIRST ESTIMATES for a BETAFPV Air65. Nothing here has been measured on our drone.
#   published: 17.25 g without battery, 65 mm motor to motor, 31 mm props, hover at 30 to 35 %
#     throttle (oscarliang.com/betafpv-air65); 24 to 27 g in flight (tAInyPilot's videos);
#     28 to 37 g of thrust a motor for the newer 0702 II (betafpv.com); 3.9 A a motor at most.
#   guessed: inertia (from where the weight sits), drag, motor lag, rotor inertia, yaw torque,
#     rotor speed and battery resistance.
#   fitted: command_exponent, so that the published thrust and hover throttle agree.
# The controller is flight_core's with its gains scaled down, because a drone this small turns
# about four times harder for the same command. FACTORY_TUNE has the real gains.
#   from BETAFPV's settings: propellers out, 670 degrees a second at full stick and 70 round the
#     middle, which are Betaflight's defaults, and its motor idle.
AIR65 = Drone(
    quad=QuadParams(
        mass_kg=0.025,
        inertia_x=6.0e-6,
        inertia_y=6.0e-6,
        inertia_z=1.0e-5,
        arm_length_m=0.0325,
        max_thrust_n=0.294,
        yaw_torque_per_thrust_m=0.005,
        drag_area_x=0.0015,
        drag_area_y=0.0015,
        drag_area_z=0.0025,
        rotor_drag_ns_per_m=0.015,
        motor_tau_s=0.020,
        rotor_inertia_kgm2=2.6e-8,
        prop_zero_thrust_speed_mps=60.0,
        full_rotor_speed_rpm=63000.0,
        command_exponent=0.71,
    ),
    controller=replace(ControllerParams().scaled(0.25), props_out=True),
    battery=BatteryParams(
        capacity_mah=300.0,
        resistance_ohm=0.025,
        reference_v=4.0,
        motor_full_current_a=3.9,
        idle_current_a=0.35,
    ),
)

# The flight controller settings that a new Air65 comes with, by the listing that Oscar Liang
# published (intofpv.com/t-cli-dump-for-betafpv-air65-1s-65mm-whoop), in the units above:
# Betaflight's PTERM_SCALE, ITERM_SCALE and DTERM_SCALE, over its mixer's 1000, and 2.5 times as
# much I in yaw. Its filters are more elaborate than ours, and the cutoffs here are only near to
# them. The policies learned with AIR65's own controller, which is as quick in roll and pitch but
# takes three times as long to reach a yaw rate.
FACTORY_TUNE = ControllerParams(
    kp=(67 * 0.032029e-3, 77 * 0.032029e-3, 67 * 0.032029e-3),
    ki=(119 * 0.244381e-3, 138 * 0.244381e-3, 2.5 * 119 * 0.244381e-3),
    kd=(44 * 0.000529e-3, 50 * 0.000529e-3, 0.0),
    kf=(0.0, 0.0, 0.0),
    d_cutoff_hz=60.0,
    gyro_cutoff_hz=300.0,
    tpa_rate=0.55,
    props_out=True,
)

# And those of an Air65 II Racing, by a listing of its settings
# (whooptool.com/samples/air65ii-racing), with Betaflight's FEEDFORWARD_SCALE as well. Betaflight
# moves D between two values, and this is halfway. Nothing else about that drone is in here yet.
RACING_II_TUNE = replace(
    FACTORY_TUNE,
    kp=(45 * 0.032029e-3, 49 * 0.032029e-3, 45 * 0.032029e-3),
    ki=(63 * 0.244381e-3, 70 * 0.244381e-3, 2.5 * 63 * 0.244381e-3),
    kd=(32 * 0.000529e-3, 34.5 * 0.000529e-3, 0.0),
    kf=(47 * 0.00013754e-3, 52 * 0.00013754e-3, 47 * 0.00013754e-3),
    tpa_rate=0.60,
    tpa_breakpoint=0.21,
    motor_idle=0.014,  # its dynamic idle, 3,000 rpm
)

TUNES = {
    "simulator": AIR65.controller,
    "air65": FACTORY_TUNE,
    "air65-ii-racing": RACING_II_TUNE,
}
