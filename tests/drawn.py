"""Has the site's own code draw a screen, with Node, and finds what a slip leaves in one."""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, override

from air65.dashboard.dashboard import PAGE
from shared import there

NODE = shutil.which("node")
SLIPS = ("undefined", "NaN", "Infinity", "[object", "null")  # what a slip in that code leaves


class Tags(HTMLParser):
    """Follows a screen's tags: each one that opens is to be closed again, in its turn, but for
    a field to type in and a picture, which hold nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.wrong: list[str] = []
        self.marks: set[str] = set()  # of its elements, as in MARKS

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in {"input", "img"}:
            self.open.append(tag)
        self.marks |= {name.removeprefix("data-") for name, _ in attrs if name.startswith("data-")}

    @override
    def handle_endtag(self, tag: str) -> None:
        if not self.open or self.open.pop() != tag:
            self.wrong.append(tag)


def read(screen: str) -> Tags:
    tags = Tags()
    tags.feed(screen)
    tags.close()
    return tags


def faults(screen: str) -> list[str]:
    """What is wrong with a drawn screen: what a slip in the page's code leaves in it, and the
    tags that are not closed in their turn."""
    tags = read(screen)
    return [slip for slip in SLIPS if slip in screen] + tags.wrong + tags.open


def answer(folder: Path, script: str, *given: str) -> Any:
    """What a script says when Node runs it with the page's folder and what else it is given."""
    path = folder / "asks.mjs"
    path.write_text(script, encoding="utf-8")
    asked = [there(NODE), str(path), str(PAGE), *given]  # without Node, none of these run
    said = subprocess.run(asked, capture_output=True, text=True, check=False, timeout=60)
    assert said.returncode == 0, said.stderr
    return json.loads(said.stdout)
