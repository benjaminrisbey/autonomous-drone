"""Has a real browser run the site's own code, and tells what a script in it found."""

import json
import re
import shutil
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, override

from air65.dashboard.dashboard import PAGE

BROWSER = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome"))), None)


class Quiet(SimpleHTTPRequestHandler):
    @override
    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def beside_the_page(folder: Path) -> Generator[tuple[Path, str]]:
    """A copy of the page's folder, to put a page of a test's own in, and the address of both."""
    page = shutil.copytree(PAGE, folder / "page")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(folder))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield page, f"http://127.0.0.1:{server.server_port}/page"
        server.shutdown()


def found(address: str, folder: Path, *more: str) -> dict[str, Any]:
    """What the page there puts in its title, as JSON."""
    command = [str(BROWSER), "--headless", "--no-sandbox", "--disable-gpu", "--dump-dom"]
    command += [f"--user-data-dir={folder / 'browser'}", "--window-size=1200,800", *more, address]
    told = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    title = re.search(r"<title>(.+?)</title>", told.stdout)
    assert title, told.stderr
    return json.loads(title[1])
