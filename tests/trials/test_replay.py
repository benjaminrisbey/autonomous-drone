"""The command that writes a page to replay a race."""

import sys
from pathlib import Path

import pytest

from air65.trials import replay


@pytest.mark.parametrize(("said", "hard"), [([], False), (["--hard"], True)])
def test_a_random_circuit_is_as_hard_as_the_command_says(monkeypatch, tmp_path, said, hard):
    asked = []

    def page(policies: list[Path], circuit: str | int, *_: object, **more: object) -> str:
        asked.append((policies, circuit, more.get("hard", False)))
        return "a page"

    out = tmp_path / "race.html"
    monkeypatch.setattr(replay, "replay", page)
    monkeypatch.setattr(sys, "argv", ["replay", "p.pt", "--random", "7", "--out", str(out), *said])
    replay.main()
    assert asked == [([Path("p.pt")], 7, hard)]
    assert out.read_text(encoding="utf-8") == "a page"
