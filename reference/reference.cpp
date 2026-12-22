// Flies drone-project's own simulated quad with its own FlightController, so that the PyTorch
// simulator can be checked against them. Nothing of theirs is copied here: it is linked in.
//
//   reference <steps per stick reading> <flight seconds' readings on stdin>
//
// stdin: first line, the 15 numbers of sim::QuadParams in the order below and a gain scale; then
// one line per stick reading (100 a second): roll pitch yaw throttle.
// stdout: one line per reading, after flying it: position, velocity, attitude, rate, commands,
// rotor speeds. The gyro is perfect. The quad starts level, 100 m up, motors stopped.

#include <fc/flight_controller.hpp>
#include <sim/motor.hpp>
#include <sim/quad.hpp>

#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace {
void scale(fc::PidGains& g, float by) {
    g.kp *= by;
    g.ki *= by;
    g.kd *= by;
    g.kf *= by;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const int substeps = std::atoi(argv[1]);
    const float dt = 0.01F / static_cast<float>(substeps);

    sim::QuadParams p;
    float gain_scale = 1.0F;
    std::cin >> p.mass_kg >> p.inertia_kgm2.x >> p.inertia_kgm2.y >> p.inertia_kgm2.z >>
        p.arm_length_m >> p.max_thrust_n >> p.yaw_torque_per_thrust_m >> p.drag_area_m2.x >>
        p.drag_area_m2.y >> p.drag_area_m2.z >> p.rotor_drag_ns_per_m >> p.motor_tau_s >>
        p.rotor_inertia_kgm2 >> p.prop_zero_thrust_speed_mps >> p.full_rotor_speed_rpm >>
        gain_scale;

    fc::Config cfg;
    cfg.loop_dt = dt;
    cfg.calibration.samples = static_cast<std::uint32_t>(100 * substeps);
    scale(cfg.rates.roll, gain_scale);
    scale(cfg.rates.pitch, gain_scale);
    scale(cfg.rates.yaw, gain_scale);
    // Its take-off guard disarms a quad that pushes hard before it has flown steadily, as these
    // flights do on purpose. The PyTorch controller has no guard to compare it with.
    cfg.runaway.enabled = false;
    fc::FlightController controller(cfg);

    // On the ground: calibrate for 3 s, then arm with the throttle down for 1 s. Whole stick
    // readings, so the flight starts on one.
    fc::RcInput rc;
    rc.link_ok = true;
    rc.mode = fc::Mode::Acro;
    const fc::ImuSample still{.gyro_dps = {}, .accel_g = {.x = 0.0F, .y = 0.0F, .z = -1.0F}};
    for (int i = 0; i < 400 * substeps; ++i) {
        rc.arm_switch = i >= 300 * substeps;
        controller.update(still, rc, dt);
    }
    if (controller.state().arm_state != fc::ArmState::Armed) {
        std::fprintf(stderr, "did not arm: block %d\n",
                     static_cast<int>(controller.state().arm_block));
        return 1;
    }

    sim::Quad quad(p);
    sim::QuadState start;
    start.position_m.z = -100.0F;
    start.on_ground = false;
    quad.reset(start);
    while (std::cin >> rc.roll >> rc.pitch >> rc.yaw >> rc.throttle) {
        fc::MotorOutputs out;
        for (int i = 0; i < substeps; ++i) {
            fc::ImuSample imu = still;
            imu.gyro_dps = quad.state().rate_rps * fc::kDegPerRad;
            out = controller.update(imu, rc, dt);
            quad.step(out, dt);
        }
        if (controller.state().arm_state != fc::ArmState::Armed) {
            std::fprintf(stderr, "disarmed in flight\n");
            return 1;
        }
        const sim::QuadState& s = quad.state();
        std::printf("%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g",
                    s.position_m.x, s.position_m.y, s.position_m.z, s.velocity_mps.x,
                    s.velocity_mps.y, s.velocity_mps.z, s.attitude.w, s.attitude.x, s.attitude.y,
                    s.attitude.z, s.rate_rps.x, s.rate_rps.y, s.rate_rps.z);
        for (const float m : out.m) {
            std::printf(" %.9g", m);
        }
        for (const sim::Motor& m : quad.motors()) {
            std::printf(" %.9g", m.speed());
        }
        std::printf("\n");
    }
    return 0;
}
