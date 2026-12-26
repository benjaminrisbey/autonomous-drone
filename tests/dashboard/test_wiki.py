"""The wiki, held against the programs that it tells of."""

import argparse
import importlib
import json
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
from drawn import NODE, answer, faults, read

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

ROOT = Path(cli.__file__).parents[2]
PAGES = ("workflow", "train", "settings", "results", "flying")
LEFT_OUT = {"keep_history"}  # what the wiki need not tell of
# Asks the page's own code for the wiki's words, for each of its pages, and for what a search finds.
ASKS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {PAGES, RECIPE} = await load("wiki-text"), {finds, wiki} = await load("wiki");
const {screen} = await load("screen"), {parts} = await load("parts"), {pages} = await load("wiki");
const state = {runs: [{name: "wild26", key: "far/<wild26>"}]};
const drawn = (page, seek = "") => screen({tab: "wiki", picks: {page, seek}, state});
console.log(JSON.stringify({
  pages: PAGES, recipe: RECIPE,
  drawn: Object.fromEntries(PAGES.map(([id]) => [id, drawn(id)])),
  menu: Object.fromEntries(PAGES.map(([id]) => [id, parts("wiki", {inside: pages(id)})])),
  unknown: drawn("no such page") === drawn("workflow"),
  copied: wiki({picks: {page: "train"}, state, copied: "better-pilot-1"}),
  searched: drawn("train", '"<no'), found: drawn("train", "crash"),
  finds: Object.fromEntries(["CRASH", "gate missed", "camera angle", "", "zebra"].map(typed =>
    [typed, finds(typed).map(({id}) => id)])),
}));
"""


@pytest.fixture(scope="module")
def told(tmp_path_factory) -> dict[str, Any]:
    return answer(tmp_path_factory.mktemp("wiki"), ASKS)


def blocks(told: dict[str, Any], kind: str) -> list[Any]:
    """What all the blocks of one kind hold, such as the commands."""
    held = [block for _, _, sections in told["pages"] for _, _, held in sections for block in held]
    return [block[kind] for block in held if isinstance(block, dict) and kind in block]


def section(told: dict[str, Any], place: str) -> list[Any]:
    (held,) = [held for _, _, some in told["pages"] for name, _, held in some if name == place]
    return held


def settings(told: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What is said of each option, by the name that its program has for it."""
    held = [one for block in blocks(told, "settings") for one in block]
    named = {one["option"].replace("-", "_"): one for one in held}
    assert len(named) == len(held), "an option is told of twice"
    return named


def commands(told: dict[str, Any]) -> list[list[str]]:
    """Each command in the wiki, as the words that a shell makes of it, without where it is run and
    where its output goes."""
    lines = "\n".join(blocks(told, "run")).replace("\\\n", " ").splitlines()
    return [shlex.split(line.split(" >> ")[0]) for line in lines]


def parser() -> argparse.ArgumentParser:
    return train_circuit._parser()  # noqa: SLF001


def alike(value: Any) -> Any:
    """A value as the wiki has it: a path as text, and what has several parts as a list."""
    if isinstance(value, Path):
        return value.as_posix()
    return list(value) if isinstance(value, tuple) else value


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


def test_every_command_is_one_that_its_program_takes(told, taken):
    known = 0
    for line in commands(told):
        if "air65" not in line:
            assert line[:2] in (["cp", "real.example.toml"], ["cp", "modal.example.toml"]) or (
                line == ["uv", "run", "modal", "setup"]
            )
            if line[0] == "cp":
                assert (ROOT / line[1]).exists()
            continue
        name, *options = line[line.index("air65") + 1 :]
        assert taken(name, options), line
        known += 1
    assert known > 10


def test_every_setting_of_a_training_is_told_of_with_what_is_usual(told):
    said = settings(told)
    usual = {name: alike(value) for name, value in vars(parser().parse_args([])).items()}
    assert said.keys() == usual.keys() - LEFT_OUT
    assert {name: one["usual"] for name, one in said.items()} == {
        name: value for name, value in usual.items() if name in said
    }


def test_what_we_use_is_what_the_command_for_the_usual_training_says(told):
    (recipe,) = [line for line in commands(told) if "--guarded" in line]
    given = parser().parse_args(recipe[recipe.index("train-circuit") + 1 :])
    ours = {name: one["ours"] for name, one in settings(told).items()}
    assert ours == {name: alike(value) for name, value in vars(given).items() if name in ours}


def test_the_options_in_its_words_exist(told):
    options = set(re.findall(r"`(--[a-z-]+)", json.dumps(told["pages"])))
    known = {f"--{name.replace('_', '-')}" for name in vars(parser().parse_args([]))}
    assert len(options) > 10
    assert options <= known | {"--show", "--delay"}  # those are of other programs


def test_it_names_the_checks_as_now_does(told):
    named = re.findall(r'\["\*\*([^*]+)\*\*", "[^"]+"\]', json.dumps(section(told, "healthy")))
    source = Path(shown.__file__).read_text(encoding="utf-8")
    assert len(named) == 7
    # The one of the reward is named after what is watched.
    assert [name for name in named if f'_check("{name}"' not in source.replace("\n", "")] == [
        "Reward holding"
    ]


def test_each_page_is_drawn_without_a_slip_and_all_its_links_lead_somewhere(told):
    drawn = told["drawn"]
    assert tuple(drawn) == PAGES
    assert {name: faults(page) for name, page in drawn.items() if faults(page)} == {}
    ids = {name: re.findall(r' id="w-([\w-]+)"', page) for name, page in drawn.items()}
    every = [place for some in ids.values() for place in some]
    assert len(every) == len(set(every))
    links = 0
    for page in (*drawn.values(), told["found"]):
        for name, place in re.findall(r'href="#tab=wiki&amp;page=(\w+)&amp;place=([\w-]+)"', page):
            assert place in ids[name], place
            links += 1
        assert "page=undefined" not in page
        assert not re.search(r"\*\*|\]\(|`", page), "a mark that was not understood"
        assert read(page).marks <= {"copy", "under"}
    assert links > 40
    assert told["unknown"], "an address of old still opens the wiki"


def test_its_pages_are_in_the_menu_with_the_open_one_marked(told):
    for name, menu in told["menu"].items():
        assert faults(menu) == []
        assert re.findall(r'<a class="tab on" href="#tab=wiki&page=(\w+)"', menu) == [name]
        assert menu.count('<a class="tab') == len(PAGES)


def test_a_run_that_is_there_is_led_to_and_any_other_only_named(told):
    results = told["drawn"]["results"]
    assert (
        '<a class="leads" href="#tab=runs&amp;run=far%2F%3Cwild26%3E"><b>wild26</b></a>' in results
    )
    assert "<b>slow3</b>" in results
    assert "run=slow3" not in results


def test_a_search_finds_words_in_any_order_and_names_first(told):
    finds = told["finds"]
    assert finds["CRASH"][0] == "option-crash"
    assert "option-missed" in finds["gate missed"]
    assert "option-camera-deg" in finds["camera angle"]
    assert finds[""] == finds["zebra"] == []
    assert "Nothing found" in told["searched"]
    assert 'value="&quot;&lt;no"' in told["searched"]
    assert faults(told["found"]) == faults(told["searched"]) == []


def test_a_command_says_that_it_was_copied(told):
    assert told["copied"].count(">Copied</button>") == 1
    assert ">Copied</button>" not in told["drawn"]["train"]
