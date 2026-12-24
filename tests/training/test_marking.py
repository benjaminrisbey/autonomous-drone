"""Where the camera was in a video, and what is where in its pictures."""

import json
import math
import re
import shutil
from dataclasses import fields, replace

import pytest
import torch

from air65.hardware.receiver import Picture
from air65.hardware.setup import Setup
from air65.navigation.eyes import READOUT_S, GateEyes
from air65.navigation.joint_sight import JointEyes, JointSight
from air65.navigation.sight import SeeingPilot, wanted_by
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.real import REAL
from air65.records import footage
from air65.records.flightlog import FILM_ENDING, FlightLog, read
from air65.records.footage import Footage
from air65.tracks.circuit import load
from air65.tracks.course import placed
from air65.tracks.ground import stand
from air65.training import marking
from air65.training.labels import TESTED, Labels, RealPictures, picked, together
from air65.training.marking import FOUND, MISSED, known_nearby, mark, page
from air65.training.tracing import Poses, Scenery, Tracer, calibrated, clear, joined, slopes
from air65.training.train_detector import with_real
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import Detector, Found, loss
from air65.vision.render import Corners
from shared import EXAMPLE_SETUP, SMALL_ROOM, TWO_GATES

SECONDS = 5.0


@pytest.fixture(scope="module")
def flown():
    """A slow flight, as the detector's stand-in saw it: when, what, and where the drone was."""
    sim = Sim(AIR65, 1)
    race = stand(load(["track1"]), sim, None, 3)
    history, ahead = wanted_by(None)  # no policy: the careful pilot flies
    sight = JointSight(race, history, REAL, 3, look_first=True, looks_ahead=ahead)
    pilot = SeeingPilot(sight, None, 1, 0.3)
    eyes, everyone = JointEyes(race, 4), torch.ones(1, dtype=torch.bool)
    times, found, true = [], [], []
    for frame in range(round(SECONDS / sim.stick_dt)):
        race.step(pilot.sticks())
        if 3 * frame % 5 < 3:
            state = (
                sim.position.clone(),
                sim.attitude.clone(),
                sim.velocity.clone(),
                sim.rate.clone(),
            )
            times.append(frame * sim.stick_dt)
            found.append(eyes.picture(state, everyone))
            true.append(Poses(*(x.double() for x in state)))
    seen = Found(*(torch.cat([getattr(f, n) for f in found]) for n in ("spot", "middle", "sure")))
    return torch.tensor(times).double(), seen, joined(true), eyes


@pytest.fixture(scope="module")
def traced(flown):
    times, found, _, _ = flown
    tracer = Tracer(Scenery.of(load(["track1"])), Lens(), READOUT_S)
    return tracer, tracer.trace(times, found)


def test_a_step_and_back():
    random = torch.Generator().manual_seed(0)
    by = torch.randn(5, 12, generator=random).double()
    start = Poses(*(torch.randn(5, k, generator=random).double() for k in (3, 4, 3, 3)))
    start = replace(start, attitude=start.attitude / start.attitude.norm(dim=-1, keepdim=True))
    torch.testing.assert_close(start.moved(by).beyond(start), by)


def test_it_knows_where_the_camera_was(flown, traced):
    times, _, true, eyes = flown
    tracer, traces = traced
    pictures = torch.cat([t.pictures for t in traces])
    assert len(pictures) > 0.7 * len(times)
    poses, truth = joined([t.poses for t in traces]), true[pictures]
    off = (poses.position - truth.position).norm(dim=-1)
    assert off.median() < 0.02
    here = tracer.scenery.find(poses.view(READOUT_S), tracer.lens)
    there = tracer.scenery.find(truth.view(eyes.readout.item()), eyes.lens)
    _, h = slopes(poses, tracer.scenery.points, tracer.lens, READOUT_S)
    doubt = torch.einsum("bkpi,bij,bkpj->bk", h, torch.cat([t.cov for t in traces]), h) / 2
    seen = clear(here) & clear(there) & (doubt.sqrt() < marking.CERTAIN_PX)
    apart = (here.spot - there.spot).norm(dim=-1).flatten(1)[seen]
    assert apart.median() < 1.0
    assert apart.quantile(0.95) < 2.5


def test_it_finds_out_about_the_lens(flown, traced):
    times, found, _, eyes = flown
    wrong = replace(traced[0], lens=Lens(diagonal_deg=156.0, middle_x=163.0))
    for _ in range(2):
        wrong = calibrated(wrong, found, wrong.trace(times, found))
    assert wrong.lens.diagonal_deg == pytest.approx(eyes.lens.diagonal_deg.item(), abs=1.5)
    assert wrong.lens.middle_x == pytest.approx(eyes.lens.middle_x.item(), abs=1.5)


def test_it_doesnt_make_up_a_place(flown):
    """The answers of a detector that finds only things that aren't on the plan."""
    times, found, _, _ = flown
    random = torch.Generator().manual_seed(1)
    spots = torch.rand(60, *found.spot.shape[1:], generator=random)
    spots = spots * torch.tensor([float(WIDTH), float(HEIGHT)])
    sure = (torch.arange(spots.shape[1]) < 7).float().expand(60, -1)
    tracer = Tracer(Scenery.of(load(["track1"])), Lens(), READOUT_S)
    assert tracer.trace(times[:60], Found(spots, spots, sure)) == []


def test_it_works_among_gates_too():
    """Someone carries the camera round, looking at two gates."""
    course = placed(SMALL_ROOM, TWO_GATES)
    race = stand(course, Sim(AIR65, 1))
    eyes, everyone = GateEyes(race, 4), torch.ones(1, dtype=torch.bool)
    eyes.hard = torch.ones_like(eyes.hard)
    times = torch.arange(90).double() / 60
    place, still = torch.zeros(90, 3), torch.zeros(90, 3)
    place[:, 0], place[:, 2] = -2.0 + 0.3 * times, -0.5 * times.clamp(max=1.5)
    speed = torch.tensor([[0.3, 0.0, -0.5]]).expand(90, -1)
    level = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(90, -1)
    found = []
    for i in range(90):
        one = slice(i, i + 1)
        found.append(eyes.picture((place[one], level[one], speed[one], still[one]), everyone))
    seen = Found(*(torch.cat([getattr(f, n) for f in found]) for n in ("spot", "middle", "sure")))
    traces = Tracer(Scenery.of(course), Lens(), READOUT_S).trace(
        times, seen, torch.tensor([-2.0, 0.0, 0.0])
    )
    assert sum(len(t.pictures) for t in traces) > 60
    for trace in traces:
        off = trace.poses.position - place[trace.pictures]
        assert off.norm(dim=-1).median() < 0.05


def test_what_was_there_before_and_after_was_there(traced):
    _, [trace, *_] = traced
    fits = torch.zeros_like(trace.fits)
    fits[[3, 9], 0] = True  # seen, missed for a while, and seen again
    fits[3, 1] = True  # seen, and never again
    times = trace.pictures.double() / 60
    all_times = torch.zeros(int(trace.pictures.max()) + 1).double()
    all_times[trace.pictures] = times
    nearby = known_nearby(all_times, [replace_fits(trace, fits)])
    assert nearby[4:9, 0].all()
    assert not nearby[:4, 0].any()
    assert not nearby[:, 1].any()


def replace_fits(trace, fits):
    return type(trace)(trace.pictures, trace.poses, trace.cov, trace.which, fits)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg does the encoding")
def test_a_video_becomes_marked_pictures(flown, tmp_path, monkeypatch):
    times, found, true, eyes = flown
    monkeypatch.setattr(footage, "KEPT", len(times))  # all at once, and not 60 a second
    log = FlightLog.new(tmp_path, "by-hand", filmed=True, source="by hand")
    video = Footage(log.path.with_suffix(FILM_ENDING), log.filmed)
    grey = torch.full((HEIGHT, WIDTH, 3), 90, dtype=torch.uint8).numpy()
    for when in times.tolist():
        video.add(Picture(0.0, grey), when)
    assert video.close() is None
    log.close()
    flight = read(log.path)
    monkeypatch.setattr(marking, "seen_in", lambda *_: (times, found))  # so no detector is asked
    setup = Setup.read(EXAMPLE_SETUP)
    setup = replace(setup, place=None)
    _, _, traces, marks = mark(flight, setup, Scenery.of(load(["track1"])), Detector(), "cpu")

    labels, states = marks.labels, [s for row in marks.state for s in row]
    assert len(labels) > 0.7 * SECONDS / marking.EVERY_S * 0.9
    assert set(labels.numbers.tolist()) <= set(torch.cat([t.pictures for t in traces]).tolist())
    truth = Scenery.of(load(["track1"])).find(
        true[labels.numbers].view(eyes.readout.item()), eyes.lens
    )
    apart = (labels.corners.spot - truth.spot).norm(dim=-1).flatten(1)
    asked = torch.tensor([[s in (FOUND, MISSED) for s in row] for row in marks.state])
    assert apart[asked].quantile(0.95) < 2.5
    # The stand-in misses about a fifth of joints this small.
    assert 0 < states.count(MISSED) < 0.4 * states.count(FOUND)

    file = tmp_path / "labels.pt"
    labels.save(file)
    marking.drop([str(file), str(labels.numbers[2].item())])
    assert labels.numbers[2] not in Labels.load(file).numbers
    html = page(flight, times, marks, file)
    in_page = re.search(r"const told = (.*);\n", html)
    assert in_page
    told = json.loads(in_page[1])
    assert len(told["pictures"]) == len(labels)
    assert told["pictures"][0][2].startswith("data:image/jpeg;base64,/9j/")


def some_labels(n: int, joints: int) -> Labels:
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
    return Labels(pictures, corners, torch.arange(n) * 6)


def test_pictures_can_be_left_out(tmp_path):
    labels = some_labels(5, 3)
    labels.save(tmp_path / "a.pt")
    back = Labels.load(tmp_path / "a.pt").without([6, 24])
    assert back.numbers.tolist() == [0, 12, 18]
    assert torch.equal(back.corners.spot, labels.corners.spot[[0, 2, 3]])
    with pytest.raises(ValueError, match=r"no pictures \[7\]"):
        labels.without([7])


def test_what_is_tested_with_is_never_learned_from(tmp_path):
    some_labels(20, 3).save(tmp_path / "a.pt")
    learn = RealPictures([tmp_path / "a.pt"], 64, 0, "cpu")
    test = RealPictures([tmp_path / "a.pt"], 64, 0, "cpu", testing=True)
    assert len(test.pictures) == round(20 * TESTED)
    first = {tuple(s) for s in learn.corners.spot[:, 0, 0].tolist()}
    assert not first & {tuple(s) for s in test.corners.spot[:, 0, 0].tolist()}


def test_marks_stay_on_their_pictures_when_those_are_turned_round(tmp_path):
    some_labels(20, 3).save(tmp_path / "a.pt")
    x, corners = RealPictures([tmp_path / "a.pt"], 32, 0, "cpu").next()
    brightest = x.sum(1).flatten(1).argmax(-1)
    spot = torch.stack((brightest % WIDTH, brightest // WIDTH), -1) + 0.5
    assert (spot - corners.spot[:, 0, 0]).abs().max() <= 0.5 + 1e-3
    assert x.min() >= 0 and x.max() <= 1


def test_real_pictures_join_a_batch(tmp_path):
    some_labels(10, 3).save(tmp_path / "a.pt")
    marked = RealPictures([tmp_path / "a.pt"], 2, 0, "cpu")
    made_up = some_labels(6, 5)
    video, corners = with_real(made_up.pictures.float(), made_up.corners, marked)
    assert len(video) == len(corners.spot) == 6
    assert corners.seen.sum((1, 2)).tolist() == [5, 5, 5, 5, 3, 3]
    answer = torch.zeros(6, 5, HEIGHT // 2, WIDTH // 2)
    assert math.isfinite(loss(answer, corners).item())
    gates = replace(picked(made_up.corners, slice(6)), seen=torch.ones(6, 5, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="a detector each"):
        with_real(video, gates, marked)


def test_corners_are_joined_field_by_field():
    both = together([some_labels(2, 3).corners, some_labels(3, 5).corners])
    for field in fields(Corners):
        assert getattr(both, field.name).shape[:2] == (5, 5)
