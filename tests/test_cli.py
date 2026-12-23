"""The air65 command: every program has a name, and gets its own options."""

import ast
import runpy
import sys
from pathlib import Path

import pytest

import air65
from air65 import cli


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
    assert "Watch thousands of drones race, live, in a window drawn with Raylib\n" in said
    assert "Tests a trained policy\n" in said  # and no more of that line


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


def test_the_package_itself_runs_as_the_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["python -m air65"])
    runpy.run_module("air65", run_name="__main__")
    assert capsys.readouterr().out.startswith("usage: air65 COMMAND")
