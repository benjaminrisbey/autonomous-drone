"""Working out the position from the gates seen, and flying on it."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor

from air65.navigation.estimator import Filter
from air65.navigation.eyes import PICTURES_HZ, READOUT_S, filmed
from air65.navigation.joint_sight import JointSight
from air65.navigation.sight import FROZEN_S, GateSight, SeeingPilot, wanted_by
from air65.navigation.slopes import DELAY, PLACE, SIZE, SPEED, STRENGTH, TILT
from air65.paths import SAVED
from air65.physics import quat
from air65.physics.params import AIR65, RACING_II_TUNE
from air65.physics.sim import STICK_HZ, Sim
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import ITSELF, Policy, Wants, to_action
from air65.pilots.real import EXACT, REAL, GateLink, LearnedPilot
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace, Starts
from air65.tracks.course import Room, random_tracks
from air65.tracks.ground import stand
from air65.tracks.race import Race
from air65.trials.seeing import fly
from air65.vision.camera import Lens, View
from air65.vision.detector import Found
from air65.vision.pipework import find_joints
from air65.vision.real_rooms import RealRooms, RealScene, directions
from air65.vision.render import Scene


def perfect_pictures(n: int, seed: int = 0):
    """n still drones before gates, a filter that has not started, and all the corners in view."""
    random = torch.Generator().manual_seed(seed)
    tracks = random_tracks(Room(), n, seed)
    leg = torch.floor(torch.rand(n, generator=random) * tracks.count)
    position, first, _ = tracks.line(leg + 0.3)
    half = torch.atan2(first[:, 1], first[:, 0]) / 2
    zero = torch.zeros(n)
    attitude = torch.stack((half.cos(), zero, zero, half.sin()), -1)
    still = torch.zeros(n, 3)
    view = View(position, attitude, still, still, torch.full((n,), READOUT_S))
    corners = tracks.corners().flatten(1, 2)
    spot, inside, _ = view.find(corners, Lens())
    middle, _, _ = view.find(tracks.middles, Lens())
    found = Found(spot, middle.repeat_interleave(4, 1), inside.float())
    # Order must not matter.
    order = torch.randperm(24, generator=random)
    found = Found(found.spot[:, order], found.middle[:, order], found.sure[:, order])
    return tracks, position, attitude, still, found, Filter(n, "cpu", Room(), Lens(), READOUT_S)


def test_the_camera_is_slower_than_the_radio_and_evenly_so():
    second = round(STICK_HZ)
    took = [filmed(frame) for frame in range(-second, 2 * second)]  # a late picture counts back
    assert {sum(took[i : i + second]) for i in range(2 * second)} == {PICTURES_HZ}
    assert all(took[i] or took[i + 1] for i in range(len(took) - 1))
    assert took[second : second + 5] == [True, False, True, False, True]  # as the pilots learned it
    # A thousand drones are asked at once, each with its own delay.
    assert filmed(torch.arange(-second, 2 * second)).tolist() == took


def test_pictures_pull_it_to_the_right_place():
    n = 60
    tracks, position, attitude, still, found, f = perfect_pictures(n)
    everyone = torch.ones(n, dtype=torch.bool)
    wrong = 0.08 * torch.randn(n, 3, generator=torch.Generator().manual_seed(1))
    turned = quat.integrate(attitude, 0.4 * wrong.flip(-1), 1.0)
    f.reset(everyone, position + wrong, still, turned, torch.ones(n))
    for _ in range(40):  # two thirds of a second; it is careful, as the map may be wrong
        f.correct(found, tracks, everyone)
    enough = f.used >= 4
    assert enough.float().mean() > 0.8
    off = (f.position - position).norm(dim=-1)[enough]
    assert off.median() < 0.25 * wrong.norm(dim=-1).median()


def test_no_picture_changes_nothing_and_leaves_it_as_doubtful():
    n = 10
    tracks, position, attitude, still, found, f = perfect_pictures(n)
    f.reset(torch.ones(n, dtype=torch.bool), position + 0.05, still, attitude, torch.ones(n))
    before, doubt = f.position.clone(), f.cov.clone()
    f.correct(found, tracks, torch.zeros(n, dtype=torch.bool))
    torch.testing.assert_close(f.position, before)
    torch.testing.assert_close(f.cov, doubt, atol=1e-5, rtol=1e-3)


def test_doubt_grows_without_pictures_and_shrinks_with_them():
    n = 10
    tracks, position, attitude, still, found, f = perfect_pictures(n)
    everyone = torch.ones(n, dtype=torch.bool)
    f.reset(everyone, position, still, attitude, torch.ones(n))
    f.correct(found, tracks, everyone)

    def doubt() -> torch.Tensor:
        return f.cov.diagonal(dim1=1, dim2=2)[:, :3].sum(-1)

    start = doubt()
    for _ in range(20):
        f.predict(torch.zeros(n, 12, 4), 5.5)
    grown = doubt()
    assert (grown > 1.1 * start).all()
    for _ in range(5):
        f.correct(found, tracks, everyone)
    assert (doubt() < grown)[f.used >= 4].all()


def test_it_follows_real_flights_and_learns_strength_and_delay():
    """The policy flies on the truth, and the filter only watches."""
    from air65.pilots.real import assorted

    n = 48
    torch.manual_seed(0)
    race = Race(Sim(assorted(AIR65, n, 5), n), random_tracks(Room(), n, 5, oval_share=0.0))
    race.start_on_floor(torch.ones(n, dtype=torch.bool), torch.arange(n), torch.full((n,), 0.4))
    policy = Policy.load(SAVED / "real.pt")
    pilot = SeeingPilot(GateSight(race, wanted_by(policy), REAL, 5, on_truth=True), policy)
    alive = torch.ones(n, dtype=torch.bool)
    for _ in range(250):
        alive &= ~race.step(pilot.sticks()).done
    f, sight = pilot.sight.filter, pilot.sight
    off = (f.position - sight.truth[0]).norm(dim=-1)[alive]
    assert alive.sum() > 40
    # The gates it is told of are 3 cm out in each direction, so it can't do much better than that.
    assert off.median() < 0.10 and (off < 0.3).float().mean() > 0.9
    q = race.sim.quad
    strength = torch.log(q.max_thrust_n / q.mass_kg * AIR65.quad.mass_kg / AIR65.quad.max_thrust_n)
    late = sight.link.video_delay + 1 + sight.link.stick_delay - sight.expected
    for learned, truth in ((f.strength, strength), (f.delay, late)):
        assert torch.corrcoef(torch.stack((learned[alive], truth[alive])))[0, 1] > 0.7
    assert (f.cov[:, STRENGTH, STRENGTH] > 0).all() and (f.cov[:, DELAY, DELAY] > 0).all()


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_seeing_policy_flies_by_camera():
    result = fly(SAVED / "seeing.pt", n=500, laps=5)
    print(f"\n{result}")
    assert result.finished >= 0.9 * result.drones
    assert result.landed >= 0.98 * result.finished


def test_late_pictures_and_sticks_and_a_steeper_camera():
    """The policy flies on the truth, and the filter only watches."""
    n = 24
    torch.manual_seed(0)
    late = replace(REAL, video_frames=(7, 9), stick_frames=(3, 3), camera_deg=45.0)
    race = Race(Sim(AIR65, n), random_tracks(Room(), n, 5, oval_share=0.0))
    everyone = torch.ones(n, dtype=torch.bool)
    race.start_on_floor(everyone, torch.arange(n), torch.full((n,), 0.4))
    policy = Policy.load(SAVED / "real.pt")
    sight = GateSight(race, wanted_by(policy), late, 5, on_truth=True)
    tilts = sight.eyes.lens.tilt_deg  # each drone's camera sits a little differently
    assert isinstance(tilts, torch.Tensor) and (tilts - 45).abs().max() <= 0.5
    assert sight.filter.lens.tilt_deg == 45

    # Nobody can fly on pictures as old as these.
    truth = LearnedPilot(race, policy, EXACT, link=GateLink)
    alive, past = everyone, []
    for frame in range(150):
        past.append(race.sim.position.clone())
        sight.see()
        oldest = [past[max(0, frame - d)][i] for i, d in enumerate(sight.link.video_delay + 1)]
        torch.testing.assert_close(sight.truth[0][alive], torch.stack(oldest)[alive])
        action = policy.act(truth.link.see())
        truth.link.send(action)
        alive = alive & ~race.step(sight.send(action)).done
    assert alive.sum() >= 20
    assert sight.filter.used[alive].float().mean() > 2  # corners it could place
    off = (sight.filter.position - sight.truth[0]).norm(dim=-1)[alive]
    assert off.median() < 0.10


def test_it_brakes_before_the_next_gate_and_lands_softly():
    """With a filter that is right about everything, from racing speed just past a gate."""
    from air65.navigation.landing import STOPS, Lander, gentle
    from air65.pilots.policy import to_sticks

    n = 40
    tracks = random_tracks(Room(), n, 3, oval_share=0.0)
    position, first, _ = tracks.line(torch.full((n,), 0.03))
    along = first / first.norm(dim=-1, keepdim=True)
    half = torch.atan2(along[:, 1], along[:, 0]) / 2
    zero = torch.zeros(n)
    f = Filter(n, "cpu", Room(), Lens(), READOUT_S)
    everyone = torch.ones(n, dtype=torch.bool)
    attitude = torch.stack((half.cos(), zero, zero, half.sin()), -1)
    f.reset(everyone, position, 4.5 * along, attitude, torch.ones(n))
    race = Race(f.model, tracks)
    race.begin(everyone, torch.arange(n), torch.full((n,), 0.03))
    lander = Lander(n, position)
    lander.begin(everyone, f, tracks, torch.zeros(n, dtype=torch.long))
    assert (lander.stop <= STOPS[-1] + 0.02).all()  # none flies on to another gate
    soft, over = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    for _ in range(800):
        sticks = to_sticks(lander.action(f, tracks, 0.0))
        before = [x.clone() for x in (f.position, f.velocity, f.attitude)]
        down = race.step(sticks).crashed & ~over
        soft |= down & gentle(*before)
        over |= down
    assert soft.all()


def test_a_fall_is_not_a_landing():
    from air65.navigation.landing import gentle

    level = torch.tensor([[1.0, 0, 0, 0]])
    floor = torch.zeros(1, 3)
    assert gentle(floor, torch.tensor([[0.0, 0, 0.4]]), level)
    assert not gentle(floor, torch.tensor([[0.0, 0, 3.0]]), level)
    assert not gentle(floor, torch.tensor([[2.0, 0, 0.4]]), level)
    assert not gentle(floor - torch.tensor([0, 0, 1.0]), torch.tensor([[0.0, 0, 0.4]]), level)
    assert not gentle(floor, torch.tensor([[0.0, 0, 0.4]]), torch.tensor([[0.0, 1, 0, 0]]))


@pytest.mark.parametrize("measured_to", [None, 1.0])
def test_starts_with_the_delay_that_was_measured(measured_to):
    n = 200
    race = Race(Sim(AIR65, n), random_tracks(Room(), n, 5, oval_share=0.0))
    race.start_on_floor(torch.ones(n, dtype=torch.bool), torch.arange(n), torch.full((n,), 0.4))
    late = replace(REAL, video_frames=(3, 6), stick_frames=(1, 3), measured_to=measured_to)
    sight = GateSight(race, Wants(), late)
    sight.see()
    true = sight.link.video_delay + 1 + sight.link.stick_delay
    off = (sight.expected + sight.filter.delay - true).abs()
    if measured_to is None:
        assert off.max() > 2
    else:
        assert off.max() < measured_to + 0.3  # the first picture has already had a say


def test_the_filter_works_out_how_much_the_air_slows_each_drone():
    """The policy flies on the truth, and the filter only watches. The drones differ in nothing
    else, so what it makes of their drag is not some other difference."""
    n = 48
    torch.manual_seed(0)
    share = torch.linspace(0.6, 1.4, n)
    race = CircuitRace(Sim(AIR65, n), load(["track1"]))
    race.sim.set_drag(share)
    race.restart(torch.ones(n, dtype=torch.bool))
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    exact = replace(REAL, camera_off_deg=0.0)
    sight = JointSight(race, policy.wants, exact, 5)
    truth = CircuitLink(race, policy.wants, EXACT)
    alive = torch.ones(n, dtype=torch.bool)
    for _ in range(250):
        sight.see()
        action = policy.act(truth.see())
        truth.send(action)
        alive &= ~race.step(sight.send(action)).done
    f = sight.filter
    placed = alive & ((f.position - sight.truth[0]).norm(dim=-1) < 0.5)  # the rest are lost
    assert placed.sum() > 20
    learned, true = f.drag[placed], share.log()[placed]
    assert torch.corrcoef(torch.stack((learned, true)))[0, 1] > 0.7
    assert (learned - true).abs().median() < 0.1


def test_the_filter_works_out_where_each_joint_really_stands():
    """The policy flies on the truth, and the filter only watches, with joints 3 cm off the plan."""
    n, off = 48, 0.03
    everyone = torch.ones(n, dtype=torch.bool)
    race = CircuitRace(Sim(AIR65, n), load(["track1"]))
    race.restart(everyone)
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    sight = JointSight(race, policy.wants, replace(REAL, joint_off_m=off), 5)
    truth = CircuitLink(race, policy.wants, EXACT)
    alive = everyone.clone()
    for _ in range(250):
        sight.see()
        action = policy.act(truth.see())
        truth.send(action)
        alive &= ~race.step(sight.send(action)).done
    f = sight.filter
    placed = alive & ((f.position - sight.truth[0]).norm(dim=-1) < 0.5)  # the rest are lost
    assert placed.sum() > 20
    believed = f.cov.diagonal(dim1=1, dim2=2)[:, SIZE:].unflatten(-1, (-1, 3)).sqrt()
    left = sight.joints + f.astray - race.mine.joints
    known = (believed < 0.5 * off).all(-1) & placed[:, None]
    assert known[placed].float().mean() > 0.8
    # Medians, as a few have mixed joints up at the start.
    typical = left[known].abs().median() / 0.674
    assert typical < 0.5 * off
    assert typical < 1.3 * believed[known].median()  # and it knows how well
    # So the pilot aims nearer to the middle of each gate than by the plan it was told.
    told, learnt = (
        (gates.middle - race.mine.middle)[placed].abs().median()
        for gates in (sight.map(), sight.standing())
    )
    assert learnt < 0.7 * told

    f.reset(everyone, f.position, f.velocity, f.attitude, torch.ones(n))
    assert not f.astray.any()  # a new flight may be among other pipes


def test_it_tells_joints_apart_even_when_its_place_is_out(monkeypatch):
    """As after a hard turn with none in view. The nearest joint is often the wrong one then: taking
    that one went wrong for a sixth of these drones."""
    n = 1000
    everyone = torch.ones(n, dtype=torch.bool)
    torch.manual_seed(0)
    race = CircuitRace(Sim(AIR65, n), load(["track1"]), starts=Starts(0.0))
    race.restart(everyone)
    sim, joints, still = race.sim, race.mine.joints, torch.zeros(n, 3)
    view = View(sim.position, sim.attitude, still, still, torch.full((n,), READOUT_S))
    spot, inside, _ = view.find(joints, Lens())
    f = Filter(n, "cpu", None, Lens(), READOUT_S)
    turned = quat.integrate(sim.attitude, 0.03 * torch.randn(n, 3), 1.0)
    f.reset(everyone, sim.position + 0.1 * torch.randn(n, 3), still, turned, torch.ones(n))
    f.cov[:, PLACE, PLACE], f.cov[:, TILT, TILT] = 0.1**2 * torch.eye(3), 0.03**2 * torch.eye(3)
    pairs = []

    def whose(found: Found, *more: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pairs.append(Filter.whose(f, found, *more))
        return pairs[-1]

    monkeypatch.setattr(f, "whose", whose)
    f.correct_by_points(Found(spot, spot, inside.float()), joints, everyone)
    [(which, paired)] = pairs
    many = inside.sum(-1) >= 5
    wrong = paired & (which != torch.arange(joints.shape[1]))
    assert many.sum() > 100
    assert wrong[many].any(-1).float().mean() < 0.05
    assert paired[many].sum() > 0.75 * inside[many].sum()


def test_the_filter_knows_the_drones_settings_but_not_its_weight():
    drone = replace(AIR65, controller=RACING_II_TUNE, quad=replace(AIR65.quad, mass_kg=0.03))
    sight = JointSight(CircuitRace(Sim(drone, 2), load(["track1"])), Wants())
    assert sight.filter.model.controller.cfg == RACING_II_TUNE
    assert (sight.filter.model.quad.mass_kg == AIR65.quad.mass_kg).all()


@pytest.mark.parametrize("off", [REAL.camera_off_deg, 2.0])
def test_a_camera_may_look_elsewhere_than_the_pilot_thinks(off):
    race = Race(Sim(AIR65, 200), random_tracks(Room(), 200, 0, "cpu"))
    sight = GateSight(race, Wants(1), replace(REAL, camera_off_deg=off))
    tilts = sight.eyes.lens.tilt_deg  # one for each drone
    assert isinstance(tilts, torch.Tensor)
    wrong = (tilts - REAL.camera_deg).abs()
    assert 0.9 * off < wrong.max() <= off + 1e-4
    assert sight.lens.tilt_deg == REAL.camera_deg


def test_only_gates_can_be_found():
    race = CircuitRace(Sim(AIR65, 2), load(["track1"]))
    with pytest.raises(ValueError, match="only gates can be found, not pipes"):
        JointSight(race, Wants(), find_gates=True)


def test_a_pilot_refuses_a_sight_that_was_made_for_another_policy():
    race = Race(Sim(AIR65, 2), random_tracks(Room(), 2, 0, "cpu"))
    policy = Policy.load(SAVED / "real.pt")
    wants = wanted_by(policy)
    assert SeeingPilot(GateSight(race, wants), policy).policy is policy
    for other in (
        replace(wants, history=wants.history + 1),
        replace(wants, looks_ahead=not wants.looks_ahead),
        replace(wants, knows_itself=not wants.knows_itself),
    ):
        with pytest.raises(ValueError, match="see wanted_by"):
            SeeingPilot(GateSight(race, other), policy)


def test_a_policy_that_wants_to_know_its_drone_is_told_what_the_filter_knows():
    race = CircuitRace(Sim(AIR65, 2), load(["track1"]))
    race.restart(torch.ones(2, dtype=torch.bool))
    sight = JointSight(race, Wants(knows_itself=True))
    plain, told = JointSight(race, Wants()).see(), sight.see()
    torch.testing.assert_close(told[:, :-ITSELF], plain)
    torch.testing.assert_close(told[:, -ITSELF:], sight.itself())

    f = sight.filter
    f.strength, f.delay, f.drag = (torch.tensor([0.0, x]) for x in (0.1, -2.0, 0.2))
    f.unfit, f.cov = torch.tensor([0.0, 0.5]), torch.zeros_like(f.cov)
    f.cov.diagonal(dim1=1, dim2=2)[1, PLACE] = 0.05**2 / 3
    f.cov.diagonal(dim1=1, dim2=2)[1, SPEED] = 0.2**2 / 3
    itself = torch.tensor([[0.0] * ITSELF, [0.5, -1.0, 0.6, 0.5, 0.4, 0.5]])
    torch.testing.assert_close(sight.itself(), itself)
    with pytest.raises(ValueError, match="nothing about the drone itself"):
        JointSight(race, Wants(knows_itself=True), on_truth=True)


def test_frozen_video_shows_nothing_new_for_a_moment():
    n, frames, often = 400, 300, 1.0
    race = CircuitRace(Sim(AIR65, n), load(["track1"]))
    sight = JointSight(race, Wants(), replace(REAL, freezes=often), 5)
    frozen = torch.stack([sight.freeze() for _ in range(frames)])
    # After each second in which none begins, one lasts 0.15 s on average.
    assert frozen.float().mean().item() == pytest.approx(0.15 / 1.15, rel=0.15)
    lasts = frozen.float().cumsum(0)  # none lasts longer than the longest
    longest = round(FROZEN_S[1] / race.sim.stick_dt) + 1
    assert (lasts[longest:] - lasts[:-longest]).max() <= longest

    sight.frozen[:] = 1000.0
    sight.fresh[:] = False
    assert all(not sight.see().isnan().any() and not _taken(sight).any() for _ in range(5))


def _taken(sight: JointSight) -> torch.Tensor:
    return sight.found[1] if sight.found else torch.zeros(1, dtype=torch.bool)


def test_joints_are_as_far_off_the_plan_as_it_is_told():
    race = CircuitRace(Sim(AIR65, 500), load(["track1"]))
    for off in (REAL.joint_off_m, 0.03):
        sight = JointSight(race, Wants(), replace(REAL, joint_off_m=off), 5)
        for again in (False, True):  # from the first flight on, as a rehearsal has only that
            if again:
                sight.forget(torch.ones(500, dtype=torch.bool))
            assert (sight.joints - race.mine.joints).std().item() == pytest.approx(off, rel=0.05)
        assert sight.filter.map_m == off


def test_it_never_thinks_that_a_standing_drone_leans_or_has_left_the_floor():
    n = 64
    race = stand(load(["track1"]), Sim(AIR65, n), None, 3)
    sight = JointSight(race, Wants(1), replace(REAL, joint_off_m=0.03), 3, look_first=True)
    idle = to_action(torch.zeros(n, 4))
    for _ in range(30):
        sight.see()
        race.step(sight.send(idle))
    f = sight.filter
    down = quat.rotate(f.attitude, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))[:, 2]
    leans = torch.rad2deg(torch.arccos(down.clamp(max=1.0)))
    assert f.model.on_ground.all()
    assert (f.position[:, 2] == 0).all()
    assert leans.quantile(0.9) < 5.0


def test_drones_can_fly_by_camera_in_a_real_room():
    """The room here ends 0.8 m round the spot its photo is from, all round, so a drone near there
    sees no joint beyond that."""
    n = 6
    everyone = torch.ones(n, dtype=torch.bool)
    race = CircuitRace(Sim(AIR65, n), load(["track1"]), seed=3)
    race.restart(everyone)
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    eyes = JointSight(race, wanted_by(policy), seed=3).eyes
    way = directions()
    eyes.move_to(
        RealRooms.of("round", torch.ones_like(way), torch.full(way.shape[:2], 0.8), height_m=0.5)
    )
    still = torch.zeros(n, 3)
    half = torch.arange(n) * torch.pi / n  # each looks another way
    attitude = torch.stack((half.cos(), 0 * half, 0 * half, half.sin()), -1)
    state = still + torch.tensor([0.0, 0.0, -0.3]), attitude, still, still

    def joints(scene: Scene | RealScene | None) -> Tensor:
        return find_joints(scene, eyes.work, View(*state, eyes.readout), eyes.lens).seen[..., 0]

    assert isinstance(eyes.scene, RealScene)
    away = (eyes.work.joints - eyes.scene.spot[:, None]).norm(dim=-1)
    behind = away - 0.8 * eyes.scene.size[:, None]
    clear = behind.abs() > 0.03  # a joint in the wall itself still shows
    assert (joints(None) & (behind > 0.03)).any()
    assert torch.equal(joints(eyes.scene) & clear, joints(None) & (behind < 0) & clear)
    assert len(eyes.picture(state, everyone).sure) == n
