"""The air65 command: every program has a name, and gets its own options."""

import ast
import re
import runpy
import sys
from pathlib import Path

import pytest

import air65
from air65 import cli
from shared import ROOT


def programs() -> set[str]:
    """Every file of the package that has a main() of its own."""
    top = Path(air65.__file__).parent
    found = set()
    for path in top.rglob("*.py"):
        body = ast.parse(path.read_text(encoding="utf-8")).body
        if any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in body):
            found.add(".".join(("air65", *path.relative_to(top).with_suffix("").parts)))
    return found - {"air65.cli"}


def test_every_program_has_a_name_and_every_name_a_program():
    assert set(cli.COMMANDS.values()) == programs()
    for name, module in cli.COMMANDS.items():
        assert name == module.rsplit(".", 1)[1].replace("_", "-")


def test_without_a_command_it_lists_them_all(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["air65"])
    cli.main()
    said = capsys.readouterr().out
    assert all(f"  {name} " in said for name in cli.COMMANDS)
    assert (
        "Fetches real rooms to draw pipes in, from 360-degree photos that are free for any use\n"
        in said
    )  # and no more of that line


def test_an_unknown_command_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["air65", "loop-the-loop"])
    with pytest.raises(SystemExit, match="no command called loop-the-loop"):
        cli.main()


def test_a_program_gets_its_options_and_its_name(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["air65", "rates", "--help"])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("usage: air65 rates ")


def test_ctrl_c_ends_a_command_without_an_error(monkeypatch):
    class Program:
        @staticmethod
        def main() -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["air65", "train-circuit"])
    monkeypatch.setattr("importlib.import_module", lambda _: Program)
    with pytest.raises(SystemExit, match="stopped"):
        cli.main()


def test_the_package_itself_runs_as_the_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["python -m air65"])
    runpy.run_module("air65", run_name="__main__")
    assert capsys.readouterr().out.startswith("usage: air65 COMMAND")


def test_what_is_written_about_starting_a_program_still_works():
    """In the README, in the example of a setup file, and at the top of each file."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    setup = (ROOT / "real.example.toml").read_text(encoding="utf-8")
    files = sorted(Path(air65.__file__).parent.rglob("*.py"))
    sources = [path.read_text(encoding="utf-8") for path in files]
    # How programs were started before there was one command. A merge can bring it back unnoticed.
    assert "python -m air65." not in "".join((readme, setup, *sources))
    started = set(re.findall(r"uv run (?:--group \w+ )?air65 ([a-z-]+)", readme))
    for source in sources:
        told = ast.get_docstring(ast.parse(source)) or ""
        started |= set(re.findall(r"^ +air65 ([a-z-]+)", told, re.MULTILINE))
    assert started
    assert started <= set(cli.COMMANDS)
