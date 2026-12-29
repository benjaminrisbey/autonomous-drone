"""Has the site's own code draw a screen, with Node, finds what a slip leaves in one, and has a
real browser lay one out."""

import json
import re
import shutil
import subprocess
import tempfile
from functools import cache
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, override

from air65.dashboard.dashboard import PAGE
from shared import there

NODE = shutil.which("node")
BROWSER = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome"))), None)
SLIPS = ("undefined", "NaN", "Infinity", "[object", "null")  # what a slip in that code leaves


class Tags(HTMLParser):
    """Follows a screen's tags: each one that opens is to be closed again, in its turn, but for
    those that hold nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.wrong: list[str] = []
        self.marks: set[str] = set()  # of its elements, as in MARKS

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in {"br", "img", "input"}:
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


def panel(screen: str, name: str) -> str:
    """The panel of a screen that has this name among its classes, or nothing."""
    found = re.search(rf'<section class="p (?:[\w-]+ )*{name}[ "].*?</section>', screen, re.DOTALL)
    return found[0] if found else ""


def words(screen: str) -> str:
    """What a screen says, without its drawings: each text of its own between two bars."""
    texts = re.split(r"<[^>]*>", re.sub(r"<svg\b.*?</svg>", "", screen, flags=re.DOTALL))
    return "|".join(["", *(said for text in texts if (said := unescape(text).strip())), ""])


def answer(folder: Path, script: str, *given: str) -> Any:
    """What a script says when Node runs it with the page's folder and what else it is given."""
    path = folder / "asks.mjs"
    path.write_text(script, encoding="utf-8")
    asked = [there(NODE), str(path), str(PAGE), *given]  # without Node, none of these run
    said = subprocess.run(asked, capture_output=True, text=True, check=False, timeout=60)
    assert said.returncode == 0, said.stderr
    return json.loads(said.stdout)


def titled(folder: Path, address: str, window: str, *flags: str) -> Any:
    """What a page's script has left in its title, as JSON, in a browser's window of some size."""
    command = [there(BROWSER), "--headless", "--no-sandbox", "--disable-gpu", "--dump-dom"]
    command += [f"--user-data-dir={folder / 'browser'}", f"--window-size={window}", *flags, address]
    told = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    title = re.search(r"<title>(.+?)</title>", told.stdout)
    assert title, told.stderr
    return json.loads(title[1])


MAIN = ("site", "style", "flying", "fly")  # the looks of the main page, in their order
FONTS = ("800 20px Large", "600 20px Chakra", "700 20px Chakra")  # the site's own
KEPT = "document.title = JSON.stringify([outerWidth - innerWidth, outerHeight - innerHeight]);"


def measured(
    folder: Path,
    window: str,
    body: str,
    script: str,
    names: tuple[str, ...] = MAIN,
    flags: tuple[str, ...] = (),
) -> Any:
    """What a script measures of a body in the site's own looks: those of the main page, or of
    the page whose looks are named. The words are set in the site's own fonts, which are others'
    width: the script runs once they are there. `flags` are told to the browser besides."""
    page = folder / "measured.html"
    page.write_text(_page(body, script, names), encoding="utf-8")
    return titled(folder, page.as_uri(), window, *flags)


def _page(body: str, script: str, names: tuple[str, ...]) -> str:
    """A page of this body in these looks, whose script runs once the site's fonts are there."""
    looks = "".join(f"<style>{(PAGE / f'{name}.css').read_text('utf-8')}</style>" for name in names)
    # The looks name the fonts by the page's folder, where they lie.
    head = f'<!doctype html><title></title><base href="{PAGE.as_uri()}/">{looks}'
    head += '<header style="height:var(--head)"></header>'
    fonts = f"await Promise.all({json.dumps(FONTS)}.map(font => document.fonts.load(font)));"
    return f'{head}{body}<script type="module">{fonts}{script}</script>'


def narrow(
    folder: Path,
    wide: int,
    high: int,
    body: str,
    script: str,
    names: tuple[str, ...] = MAIN,
    flags: tuple[str, ...] = (),
) -> Any:
    """What a script measures of a body in a window as narrow as a phone's, which a headless
    browser's own window never is: under 500 px it stays as wide as that. The body lies in a frame
    of that size instead. To the looks a frame is the window whose width they ask for, so what
    they keep for the narrowest phones holds there, as it does not in a box of that width. A phone
    lays the bar that tells how far a page is moved over the page, and keeps no room for it."""
    body = f"<style>html{{scrollbar-gutter:auto}}</style>{body}"
    inside = _page(body, f"{script}\nparent.document.title = document.title;", names)
    frame = f'<iframe style="width:{wide}px;height:{high}px;border:0" srcdoc="{escape(inside)}">'
    page = folder / "narrow.html"
    page.write_text(f"<!doctype html><title></title>{frame}</iframe>", encoding="utf-8")
    return titled(folder, page.as_uri(), f"{wide + 300},{high + 400}", *flags)


@cache
def _kept() -> tuple[int, int]:
    """Of a window's width and height, what a headless browser keeps for itself."""
    with tempfile.TemporaryDirectory() as folder:
        wide, high = measured(Path(folder), "900,900", "", KEPT)
    return wide, high


def window(wide: int, high: int) -> str:
    """The window whose page is this large. A headless browser keeps some of its window for
    itself, 200 px of its height where this was written: a page is lower than the window that
    `measured` is told. Where a test is about a page of one size, it asks for its window here."""
    kept = _kept()
    return f"{wide + kept[0]},{high + kept[1]}"
