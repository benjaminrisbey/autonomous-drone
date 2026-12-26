"""The wiki, which GitHub shows from wiki/, held against the programs that it tells of."""

import argparse
import importlib
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from air65 import cli
from air65.dashboard import shown
from air65.training import train_circuit

ROOT = Path(cli.__file__).parents[2]
WIKI = ROOT / "wiki"
PAGES = {path.stem: path.read_text(encoding="utf-8") for path in sorted(WIKI.glob("*.md"))}
WHOLE = "\n".join(PAGES.values())
SETTINGS = ["Setting", "Usual", "Ours", "What it does", "When to change it"]


def rows(page: str) -> list[list[str]]:
    """The cells of each line of a page's tables, their heads too."""
    lines = re.findall(r"^\| (.+) \|$", page, re.MULTILINE)
    return [[cell.strip() for cell in line.split(" | ")] for line in lines]


def settings() -> dict[str, tuple[str, str]]:
    """What the wiki says is usual and ours for each option, by the name its program has for it."""
    told = [row for row in rows(PAGES["Settings"]) if len(row) == len(SETTINGS)]
    told = [row for row in told if row != SETTINGS and row[0] != "---"]
    named = {name.strip("`-").replace("-", "_"): (usual, ours) for name, usual, ours, *_ in told}
    assert len(named) == len(told), "an option is told of twice"
    return named


def commands() -> list[list[str]]:
    """Each command in the wiki, as the words that a shell makes of it, without where its output
    goes."""
    typed = "\n".join(re.findall(r"```bash\n(.+?)\n```", WHOLE, re.DOTALL))
    lines = typed.replace("\\\n", " ").splitlines()
    return [shlex.split(line.split(" >> ")[0]) for line in lines]


def parser() -> argparse.ArgumentParser:
    return train_circuit._parser()  # noqa: SLF001


def said(options: argparse.Namespace) -> dict[str, str]:
    """Values of options as the wiki has them."""

    def as_told(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "on" if value else "off"
        parts = value if isinstance(value, (list, tuple)) else [value]
        return " ".join(f"{part:g}" if isinstance(part, float) else str(part) for part in parts)

    return {name: as_told(value) for name, value in vars(options).items()}


def anchor(heading: str) -> str:
    """What GitHub calls a heading in an address."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


class TakenError(Exception):
    """A program has understood what it was told."""


@pytest.fixture
def taken(monkeypatch, tmp_path):
    """Has a program read its options, and stops it there."""
    shutil.copy(ROOT / "real.example.toml", tmp_path / "my-drone.toml")
    monkeypatch.chdir(tmp_path)
    reads = argparse.ArgumentParser.parse_args

    def stops(parser: argparse.ArgumentParser, *given: Any) -> None:
        reads(parser, *given)
        raise TakenError

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stops)

    def asked(name: str, options: list[str]) -> bool:
        monkeypatch.setattr(sys, "argv", [f"air65 {name}", *options])
        program = importlib.import_module(cli.COMMANDS[name])
        with pytest.raises(TakenError):
            program.main()
        return True

    return asked


def test_every_command_is_one_that_its_program_takes(taken):
    known = 0
    for line in commands():
        if line[0] == "cp":
            assert (ROOT / line[1]).exists()
        elif "air65" in line:
            name, *options = line[line.index("air65") + 1 :]
            assert taken(name, options), line
            known += 1
        else:
            assert line == ["uv", "run", "modal", "setup"]
    assert known > 10


def test_every_setting_of_a_training_is_told_of_with_what_is_usual():
    told = {name: usual.strip("`") for name, (usual, _) in settings().items()}
    usual = said(parser().parse_args([]))
    usual["remember"] = str(train_circuit.HISTORY)  # which it has where nothing is said
    assert told == usual


def test_what_we_use_is_what_the_command_for_the_usual_training_says():
    (recipe,) = [line for line in commands() if "--guarded" in line]
    given = said(parser().parse_args(recipe[recipe.index("train-circuit") + 1 :]))
    assert {name: ours.strip("`") for name, (_, ours) in settings().items()} == given


def test_the_options_in_its_words_exist():
    options = {name.replace("-", "_") for name in re.findall(r"`--([a-z-]+)", WHOLE)}
    assert options <= settings().keys() | {"show", "delay"}  # those two are of other programs


def test_it_names_the_checks_as_now_does():
    healthy = PAGES["Training"].split("## Is it going well?")[1].split("\n## ")[0]
    named = [name.strip("*") for name, *_ in rows(healthy) if name.startswith("**")]
    source = Path(shown.__file__).read_text(encoding="utf-8")
    assert len(named) == 7
    # The one of the reward is named after what is watched.
    assert [name for name in named if f'_check("{name}"' not in source] == ["Reward holding"]


def test_every_link_and_picture_leads_somewhere_and_no_picture_is_left_over():
    headings = {
        name: {anchor(heading) for heading in re.findall(r"^#+ (.+)$", page, re.MULTILINE)}
        for name, page in PAGES.items()
    }
    pictures = set()
    for says, to in re.findall(r"\[([^\]]*)\]\(([^)]+)\)", WHOLE):
        if to.startswith("https://"):
            continue
        if to.startswith("pictures/"):
            assert says, f"{to} says nothing to whoever can't see it"
            pictures.add(to)
            continue
        name, _, place = to.partition("#")
        assert name in PAGES, to
        assert not place or place in headings[name], to
    assert pictures == {f"pictures/{path.name}" for path in (WIKI / "pictures").iterdir()}
