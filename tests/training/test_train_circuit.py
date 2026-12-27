"""What a training on circuits is made of, and that an interrupted one can go on."""

import math
from dataclasses import replace

import pytest
import torch

from air65.navigation.joint_sight import JointSight
from air65.navigation.sight import UNSURE_S
from air65.navigation.slopes import PLACE
from air65.physics.params import AIR65, FACTORY_TUNE, RACING_II_TUNE
from air65.physics.sim import Sim
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.options import tuned
from air65.pilots.policy import HISTORY, Policy, Wants
from air65.pilots.real import EXACT, REAL
from air65.tracks.circuit import PIPE_RADIUS_M, load
from air65.tracks.circuit_race import CircuitRace, Outcome, Starts
from air65.tracks.random_circuits import HARD, PLAIN
from air65.training import ppo, train_circuit, train_joints
from air65.training.ppo import (
    LAST_SPREAD,
    SPREADS,
    Learner,
    load_progress,
    most_spread,
    save_progress,
)
from air65.training.saving import save_weights
from air65.training.train_circuit import (
    ENOUGH_AIR_M,
    MISSED_S,
    CircuitEnv,
    Lesson,
    _lesson,
    _parser,
    train,
)
from air65.trials import racers
from air65.vision.detector import Found


def lesson_for(command: str) -> Lesson:
    return _lesson(_parser().parse_args(command.split()))


def test_options_for_a_real_drone():
    lesson = lesson_for(
        "--circuits track2 --tune air65-ii-racing --video 3 6 --sticks 1 3 --remember 12 "
        "--camera-off 1.5"
    )
    assert lesson.conditions.camera_off_deg == 1.5
    assert lesson.circuits == ("track2",)
    assert tuned(lesson.tune).controller == RACING_II_TUNE
    assert tuned(lesson.tune).quad == AIR65.quad
    assert lesson.conditions.video_frames == (3, 6)
    assert lesson.conditions.stick_frames == (1, 3)
    assert lesson.conditions.gate_off_m == REAL.gate_off_m
    assert lesson.policy().history == 12


def test_without_options_nothing_is_different():
    lesson = lesson_for("--circuits track1")
    assert lesson == Lesson(("track1",))
    assert tuned(lesson.tune) == AIR65
    assert tuned("air65").controller == FACTORY_TUNE
    assert lesson_for("--exact").conditions == EXACT


def test_more_flights_can_start_from_the_floor(monkeypatch):
    monkeypatch.setattr(train_circuit, "FastSim", Sim)
    for share in (0.0, 1.0):
        race = lesson_for(f"--circuits track1 --drones 8 --standing {share}").race(seed=0)
        race.restart(torch.ones(8, dtype=torch.bool))
        assert (race.sim.on_ground == bool(share)).all()


def test_made_up_tracks_can_be_hard():
    plain, hard = (lesson_for(f"--circuits track1 --random 8{more}") for more in ("", " --hard"))
    assert (plain.kind, hard.kind) == (PLAIN, HARD)
    assert hard.tracks().gates.sum() > plain.tracks().gates.sum()


def test_goes_on_from_a_saved_policy_and_can_remember_more(tmp_path):
    saved = Policy(look=CIRCUIT_LOOK)
    save_weights(saved, tmp_path / "p.pt")
    same = Lesson(("track1",), carry_on=tmp_path / "p.pt").policy()
    torch.testing.assert_close(same.state_dict(), saved.state_dict())
    assert Lesson(("track1",), carry_on=tmp_path / "p.pt", remember=12).policy().history == 12


def test_how_much_it_tries_things_out_can_shrink_until_the_steps_fade():
    assert [most_spread(spent, LAST_SPREAD) for spent in (0.0, 0.3, 1.0)] == [0.0] * 3
    falling = [math.exp(most_spread(spent, 0.16)) for spent in (0.0, 0.25, 0.5, 1.0)]
    assert falling == pytest.approx([1.0, 0.4, 0.16, 0.16])
    assert most_spread(1.0, 0.01) == SPREADS[0]


def test_a_training_ends_with_as_little_chance_as_it_was_told(monkeypatch, tmp_path):
    monkeypatch.setattr(train_circuit, "FastSim", Sim)
    monkeypatch.setattr(torch, "compile", lambda function: function)
    lesson = lesson_for("--circuits track1 --drones 8 --updates 2 --last-spread 0.2")
    train(lesson, tmp_path / "p.pt")
    spread = Policy.load(tmp_path / "p.pt").log_std.exp()
    torch.testing.assert_close(spread, torch.full((4,), 0.2))


def test_a_training_that_breaks_down_leaves_the_last_good_pilot(monkeypatch, tmp_path):
    monkeypatch.setattr(train_circuit, "FastSim", Sim)
    monkeypatch.setattr(torch, "compile", lambda function: function)
    monkeypatch.setattr(ppo, "SHOW_EVERY_S", 0.0)  # it saves after every update
    improve = Learner.improve

    def breaks(learner: Learner, fade: float, most: float) -> None:
        improve(learner, fade, most)
        if learner.updates == 1:
            next(learner.policy.parameters()).data[0] = math.nan

    monkeypatch.setattr(Learner, "improve", breaks)
    lesson, out = lesson_for("--circuits track1 --drones 8 --updates 3"), tmp_path / "p.pt"
    with pytest.raises(FloatingPointError, match="broke down"):
        train(lesson, out)
    pilot, progress = Policy.load(out), load_progress(out, repr(lesson))
    assert all(weights.isfinite().all() for weights in pilot.parameters())
    assert progress is not None
    assert progress.updates == 1


@pytest.mark.parametrize("left", ["p.pt", "p.progress"])
@pytest.mark.parametrize("program", [train_circuit, train_joints])
def test_a_name_that_is_taken_is_not_written_over(program, left, monkeypatch, tmp_path):
    (tmp_path / left).write_bytes(b"hours of training")
    monkeypatch.setattr("sys.argv", ["train", "--out", str(tmp_path / "p.pt")])
    with pytest.raises(SystemExit, match="--resume"):
        program.main()
    assert {path.name for path in tmp_path.iterdir()} == {left, "p.lock"}
    assert (tmp_path / left).read_bytes() == b"hours of training"


def test_it_can_be_told_about_its_own_drone_only_by_camera(monkeypatch, capsys):
    lesson = lesson_for("--by-camera --know-itself")
    assert lesson.policy().wants == Wants(knows_itself=True)
    assert not lesson_for("--by-camera").policy().knows_itself
    monkeypatch.setattr("sys.argv", ["train-circuit", "--know-itself"])
    with pytest.raises(SystemExit):
        train_circuit.main()
    assert "--know-itself needs --by-camera" in capsys.readouterr().err


def test_being_unsure_of_its_position_costs(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda function: function)
    assert lesson_for("--by-camera --unsure -3").unsure == -3.0
    race = CircuitRace(Sim(AIR65, 3), load(["track1"]))
    env = CircuitEnv(race, JointSight(race, Wants()), first_crash=-5.0, unsure=-3.0)
    doubts = torch.tensor([0.0, 0.1, 20.0])
    env.sight.filter.cov[:] = 0.0
    env.sight.filter.cov.diagonal(dim1=1, dim2=2)[:, PLACE] = (doubts**2 / 3)[:, None]
    torch.testing.assert_close(env.sight.filter.doubt, doubts)

    before, still = env.before(), torch.zeros(3, 4)
    out = race.step(still)
    earned = env.reward(before, still, still, out)
    env.unsure = 0.0
    paid = earned - env.reward(before, still, still, out)
    torch.testing.assert_close(paid, torch.tensor([0.0, -0.003, -0.015]), atol=1e-6, rtol=0)


def test_flying_above_its_pace_costs(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda function: function)
    assert lesson_for("--pace 4").pace == 4.0
    race = CircuitRace(Sim(AIR65, 3), load(["track1"]))
    envs = [CircuitEnv(race, CircuitLink(race, Wants(), REAL), -5.0, pace=p) for p in (4.0, None)]
    before, still = envs[0].before(), torch.zeros(3, 4)
    out = race.step(still)
    race.sim.velocity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 3.0, 4.0]])
    paced, free = (env.reward(before, still, still, out) for env in envs)
    torch.testing.assert_close(paced - free, torch.tensor([0.0, 0.0, -0.03]), atol=1e-6, rtol=0)


def test_flying_close_to_a_pipe_costs_by_the_metre(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda function: function)
    assert lesson_for("--close -2").close == -2.0
    race = CircuitRace(Sim(AIR65, 5), load(["track1"]))
    envs = [CircuitEnv(race, CircuitLink(race, Wants(), REAL), -5.0, close=c) for c in (-2.0, 0.0)]
    before, still = envs[0].before(), torch.zeros(5, 4)
    out = race.step(still)
    # Beside the pipe at the edge of a gate, on the way in to its middle.
    pipe, middle = race.mine.pipes[0, 2].mean(0), race.mine.middle[0, 0]
    inwards = (middle - pipe) / (middle - pipe).norm()
    air = torch.tensor([0.0, ENOUGH_AIR_M / 2, ENOUGH_AIR_M / 2, ENOUGH_AIR_M / 2, 0.2])
    race.sim.position = pipe + inwards * (air + race.radius + PIPE_RADIUS_M)[:, None]
    torch.testing.assert_close(race.air(race.sim.position), air, atol=1e-6, rtol=0)
    race.sim.velocity = torch.tensor([1.0, 1.0, 4.0, 0.0, 4.0])[:, None] * race.mine.front[:, 0]
    close, free = (env.reward(before, still, still, out) for env in envs)
    dear = torch.tensor([-0.02, -0.005, -0.02, 0.0, 0.0])
    torch.testing.assert_close(close - free, dear, atol=1e-6, rtol=0)


def test_flying_past_a_gate_costs_points_and_ends_the_flight_soon(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda function: function)
    assert lesson_for("--missed -15").patience_s == MISSED_S < lesson_for("").patience_s
    race = CircuitRace(Sim(AIR65, 3), load(["track1"]))
    envs = [CircuitEnv(race, CircuitLink(race, Wants(), REAL), -5.0, missed=c) for c in (-15.0, 0)]
    before, still = envs[0].before(), torch.zeros(3, 4)
    out = race.step(still)
    out = replace(out, gave_up=torch.tensor([False, True, False]))
    dear, free = (env.reward(before, still, still, out) for env in envs)
    torch.testing.assert_close(dear - free, torch.tensor([0.0, -15.0, 0.0]))


def test_a_flight_that_is_lost_ends_where_a_real_one_would(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda function: function)
    assert lesson_for("--guarded --by-camera --missed -15").guarded
    race = CircuitRace(Sim(AIR65, 3), load(["track1"]))
    sight = JointSight(race, Wants(), REAL)
    env = CircuitEnv(race, sight, -5.0, missed=-15.0, guarded=True)
    nothing = torch.zeros(3, dtype=torch.bool)
    sure = torch.ones(3, 4)
    sight.found = Found(torch.zeros(3, 4, 2), torch.zeros(3, 4, 2), sure), ~nothing
    ended = []
    for frame in range(80):
        race.time = race.time + race.sim.stick_dt
        # The first sees two joints that fit, the second only one, the third two until 0.2 s.
        sight.filter.used = torch.tensor([2, 1, 2 if frame < 20 else 0])
        ended.append(env.judged(Outcome(nothing, nothing, nothing)).gave_up)
    first = torch.stack(ended).int().argmax(0).tolist()
    assert not torch.stack(ended)[:, 0].any()
    assert first[1:] == pytest.approx([100 * UNSURE_S, 20 + 100 * UNSURE_S], abs=2)


def test_drones_on_the_floor_can_be_kept_there_first(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda f: f)
    race = CircuitRace(Sim(AIR65, 64), load(["track1"]), starts=Starts(standing=1.0))
    env = CircuitEnv(race, CircuitLink(race, Wants(), REAL), -5.0, waits_s=0.6)
    env.flight_s = math.inf  # none is cut short
    assert env.wait_s.min() < 0.1
    assert 0.5 < env.wait_s.max() <= 0.6
    full, left = torch.tensor([0.0, 0.0, 0.0, 2.0]).expand(64, 4), torch.full((64,), torch.nan)
    waits = env.wait_s.clone()
    for _ in range(80):
        up = left.isnan() & ~race.sim.on_ground
        left = torch.where(up, race.time, left)
        env.step(full)
    # The motors take a moment more to lift it, and the sticks come late.
    assert not left.isnan().any()
    assert ((left > waits) & (left < waits + 0.2)).all()


def test_a_policy_learns_nothing_from_what_it_chose_while_kept_on_the_floor(monkeypatch, tmp_path):
    monkeypatch.setattr(torch, "compile", lambda f: f)
    race = CircuitRace(Sim(AIR65, 64), load(["track1"]), starts=Starts(standing=0.5))
    env = CircuitEnv(race, CircuitLink(race, Wants(), REAL), -5.0, waits_s=0.6)
    learner = ppo.Learner(env, Policy(), tmp_path / "p.pt", "")
    learner.fly()
    better, _ = learner.judged()
    held = learner.held.flatten()
    assert held.any()
    assert not held.all()
    assert (better[held] == 0.0).all()
    assert (better[~held] != 0.0).all()


def test_options_for_a_rougher_simulator():
    rough = lesson_for("--joints-off 0.03 --weak-motor 0.15 --freezes 0.2").conditions
    assert rough == replace(REAL, joint_off_m=0.03, weak_motor=0.15, freezes=0.2)


def test_a_policy_that_is_told_where_it_is_cannot_be_made_to_pay_for_doubt():
    race = CircuitRace(Sim(AIR65, 3), load(["track1"]))
    with pytest.raises(ValueError, match="only a policy that flies by camera is unsure"):
        CircuitEnv(race, CircuitLink(race, Wants(), REAL), first_crash=-5.0, unsure=-3.0)


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_a_training_goes_on_where_it_was_interrupted(tmp_path):
    out = tmp_path / "p.pt"
    lesson = Lesson(("track1", "track2"), updates=3, drones=64, tune="air65-ii-racing", remember=12)
    train(lesson, out)

    progress = load_progress(out, repr(lesson))
    assert progress is not None
    progress.updates = 2
    save_progress(out, progress)
    train(lesson, out, resume=True)
    again = load_progress(out, repr(lesson))
    assert again is not None and again.updates == 3
    assert Policy.load(out).history == 12 != HISTORY

    given = racers.Given(lesson.conditions, drone=tuned(lesson.tune))
    raced = racers.test(out, "track1", n=16, given=given)
    assert (raced.drones, raced.finished) == (16, 0)  # it has hardly learned anything
