"""Taking over the newest pilot from a training, with all that it needs."""

import hashlib
import json
from dataclasses import asdict

import pytest
import torch

from air65.navigation.joint_sight import JointSight
from air65.physics.params import FACTORY_TUNE
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import Policy
from air65.trials.pipe_pilots import PipePilot

TRACKS = ("track1", "track2")


@pytest.fixture
def left_behind(tmp_path):
    """Puts a pilot in a folder as a training does, with some of what is told about it changed."""

    def leave(**changed):
        torch.manual_seed(0)
        policy = Policy(look=CIRCUIT_LOOK)
        torch.save(policy.state_dict(), tmp_path / "pipes.pt")
        told = {
            "name": "cam9",
            "circuits": ["track1", "track2"],
            "by_camera": True,
            "controller": asdict(FACTORY_TUNE),
            "conditions": {"video_frames": [3, 6], "gate_off_m": 0.03},
            "policy_sha256": hashlib.sha256((tmp_path / "pipes.pt").read_bytes()).hexdigest(),
            "written": "2026-01-02T12:00:00+00:00",
        } | changed
        (tmp_path / "pipes.json").write_text(json.dumps(told), encoding="utf-8")
        return tmp_path, policy

    return leave


def test_the_newest_pilot_gets_the_drone_and_the_delays_it_learned_with(left_behind):
    folder, policy = left_behind()
    pilot = PipePilot.newest(TRACKS, folder)
    assert pilot.name == "cam9 of 2 January, by camera"
    assert pilot.drone.controller == FACTORY_TUNE
    assert pilot.conditions.video_frames == (3, 6)
    assert pilot.link is JointSight
    torch.testing.assert_close(pilot.policy.act[0].weight, policy.act[0].weight)


def test_a_pilot_that_is_told_where_it_is_flies_without_a_camera(left_behind):
    pilot = PipePilot.newest(TRACKS, left_behind(by_camera=False)[0])
    assert pilot.name == "cam9 of 2 January"
    assert pilot.link is CircuitLink


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"policy_sha256": "0"}, "not the policy"),  # one of the two files is older
        ({"circuits": ["track1"]}, "never practised on track2"),
        ({"conditions": {"rain": 1.0}}, "unknown.*rain"),
        ({"controller": {"magic": 1.0}}, "unknown.*magic"),
    ],
)
def test_a_pilot_that_cannot_fly_as_it_learned_is_refused(left_behind, changed, why):
    folder, _ = left_behind(**changed)
    with pytest.raises(ValueError, match=why):
        PipePilot.newest(TRACKS, folder)


def test_a_policy_of_another_shape_is_refused(left_behind):
    folder, policy = left_behind()
    saved = policy.state_dict()
    saved["act.0.weight"] = saved["act.0.weight"][:, :-1]  # is told one number less
    torch.save(saved, folder / "pipes.pt")
    told = json.loads((folder / "pipes.json").read_text(encoding="utf-8"))
    told["policy_sha256"] = hashlib.sha256((folder / "pipes.pt").read_bytes()).hexdigest()
    (folder / "pipes.json").write_text(json.dumps(told), encoding="utf-8")
    with pytest.raises(ValueError, match="another kind of policy"):
        PipePilot.newest(TRACKS, folder)


def test_no_pilot_at_all_is_told_apart(tmp_path):
    with pytest.raises(OSError, match=r"pipes\.json"):
        PipePilot.newest(TRACKS, tmp_path)
