"""Where the camera was in a video, and what is where in its pictures."""

import json
import math
import re
import shlex
import shutil
import sys
from dataclasses import fields, replace
from typing import Any

import pytest
import torch

from air65.cli import COMMANDS
from air65.hardware.receiver import Picture
from air65.hardware.setup import Setup
from air65.navigation.eyes import READOUT_S
from air65.navigation.joint_sight import JointEyes, JointSight
from air65.navigation.sight import SeeingPilot, wanted_by
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.real import REAL
from air65.records import footage
from air65.records.flightlog import FILM_ENDING, FlightLog, read
from air65.records.footage import Footage
from air65.tracks.circuit import load
from air65.tracks.ground import stand
from air65.training import marking
from air65.training.labels import TESTED, Labels, RealPictures, together
from air65.training.marking import FOUND, MISSED, known_nearby, mark, page
from air65.training.tracing import Poses, Scenery, Tracer, calibrated, clear, joined, slopes
from air65.training.train_joints import with_real
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import Detector, Found, loss
from air65.vision.render import Corners
from shared import EXAMPLE_SETUP, some_labels

SECONDS = 5.0
# A good one. Over eight of these the lens's middle came out 1.1 pixels off, and 2.4 at worst.
FLIGHT = 0


@pytest.fixture(scope="module")
def flown():
    """A slow flight, as the detector's stand-in saw it: when, what, and where the drone was."""
    sim = Sim(AIR65, 1)
    race = stand(load(["track1"]), sim, None, 3)
    wants = wanted_by(None)  # no policy: the careful pilot flies
    sight = JointSight(race, wants, REAL, FLIGHT, look_first=True)
    pilot = SeeingPilot(sight, None, 1, 0.3)
    eyes, everyone = JointEyes(race, FLIGHT + 1), torch.ones(1, dtype=torch.bool)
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


@pytest.fixture
def filmed(flown, tmp_path, monkeypatch):
    """The log of that flight, with a grey video of it. What was found in it isn't asked again."""
    times, found, _, _ = flown
    monkeypatch.setattr(footage, "KEPT", len(times))  # all at once, and not 60 a second
    log = FlightLog.new(tmp_path, "by-hand", filmed=True, source="by hand")
    video = Footage(log.path.with_suffix(FILM_ENDING), log.filmed)
    grey = torch.full((HEIGHT, WIDTH, 3), 90, dtype=torch.uint8).numpy()
    for when in times.tolist():
        video.add(Picture(0.0, grey), when)
    assert video.close() is None
    log.close()
    monkeypatch.setattr(marking, "seen_in", lambda *_: (times, found))
    return log.path


NEEDS_FFMPEG = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg does the encoding")


def told_in(page_: str) -> dict[str, Any]:
    in_page = re.search(r"const told = (.*);\n", page_)
    assert in_page
    return json.loads(in_page[1])


@NEEDS_FFMPEG
def test_the_whole_command_and_the_one_its_page_gives(filmed, tmp_path, monkeypatch, capsys):
    """A log that can't be read doesn't keep the others from being marked, and what someone has
    looked through isn't marked again."""
    other = tmp_path / "other.jsonl"
    other.write_text("")
    out = tmp_path / "it's mine"
    how = ["--setup", str(EXAMPLE_SETUP), "--device", "cpu", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", ["marking", str(other), str(filmed), *how])
    with pytest.raises(SystemExit, match="1"):
        marking.main()
    said = capsys.readouterr()
    assert said.err.startswith("other.jsonl: ")
    assert "Look through them" in said.out

    [file], [page_] = out.glob("*.pt"), out.glob("*.html")
    labels = Labels.load(file)
    told = told_in(page_.read_text(encoding="utf-8"))
    uv, run, name, program, *words = shlex.split(told["command"])
    assert [uv, run, name] == ["uv", "run", "air65"]
    assert COMMANDS[program] == marking.__name__
    monkeypatch.setattr(sys, "argv", [program, *words, str(told["pictures"][2][0])])
    marking.main()
    left = Labels.load(file)
    assert len(left) == len(labels) - 1
    assert labels.numbers[2] not in left.numbers

    monkeypatch.setattr(sys, "argv", ["marking", str(filmed), *how])
    with pytest.raises(SystemExit, match="0"):
        marking.main()
    assert len(Labels.load(file)) == len(left)


@NEEDS_FFMPEG
def test_a_video_becomes_marked_pictures(flown, filmed, tmp_path):
    times, _, true, eyes = flown
    flight = read(filmed)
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

    told = told_in(page(flight, times, marks, tmp_path / "labels.pt"))
    assert len(told["pictures"]) == len(labels)
    assert told["pictures"][0][2].startswith("data:image/jpeg;base64,/9j/")


def test_pictures_can_be_left_out(tmp_path):
    labels = some_labels(5, 3)
    labels.save(tmp_path / "a.pt")
    back = Labels.load(tmp_path / "a.pt").without([6, 24])
    assert back.numbers.tolist() == [0, 12, 18]
    assert back.video == labels.video
    assert torch.equal(back.corners.spot, labels.corners.spot[[0, 2, 3]])
    assert back.without([6, 12]).numbers.tolist() == [0, 18]  # one of them had gone before


def test_what_is_tested_with_is_never_learned_from(tmp_path):
    """Nor anything within a second of it, nor once some pictures of the video are left out."""
    labels = some_labels(100, 3)  # one in 6 of 600 pictures
    fewer = labels.without(labels.numbers[:50].tolist())
    for some in (labels, fewer):
        some.save(tmp_path / "a.pt")
        back = Labels.load(tmp_path / "a.pt")
        assert back.tested().numbers.min() == (1 - TESTED) * 600
        assert back.learned().numbers.max() < (1 - TESTED) * 600 - 60
        test = RealPictures([tmp_path / "a.pt"], 64, 0, "cpu", testing=True)
        assert torch.equal(test.corners.spot, labels.corners.spot[80:])


def test_a_video_too_short_to_learn_from_is_refused(tmp_path):
    some_labels(5, 3).save(tmp_path / "a.pt")
    with pytest.raises(ValueError, match="too little"):
        RealPictures([tmp_path / "a.pt"], 4, 0, "cpu")


def test_marks_stay_on_their_pictures_when_those_are_turned_round(tmp_path):
    some_labels(100, 3).save(tmp_path / "a.pt")
    x, corners = RealPictures([tmp_path / "a.pt"], 32, 0, "cpu").next()
    brightest = x.sum(1).flatten(1).argmax(-1)
    spot = torch.stack((brightest % WIDTH, brightest // WIDTH), -1) + 0.5
    assert (spot - corners.spot[:, 0, 0]).abs().max() <= 0.5 + 1e-3
    assert x.min() >= 0 and x.max() <= 1


def test_real_pictures_join_a_batch(tmp_path):
    some_labels(100, 3).save(tmp_path / "a.pt")
    marked = RealPictures([tmp_path / "a.pt"], 2, 0, "cpu")
    made_up = some_labels(6, 5)
    video, corners = with_real(made_up.pictures.float(), made_up.corners, marked)
    assert len(video) == len(corners.spot) == 6
    assert corners.seen.sum((1, 2)).tolist() == [5, 5, 5, 5, 3, 3]
    answer = torch.zeros(6, 5, HEIGHT // 2, WIDTH // 2)
    assert math.isfinite(loss(answer, corners).item())


def test_corners_are_joined_field_by_field():
    both = together([some_labels(2, 3).corners, some_labels(3, 5).corners])
    for field in fields(Corners):
        assert getattr(both, field.name).shape[:2] == (5, 5)
