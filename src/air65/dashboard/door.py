"""The door of a dashboard that stands on the internet: who is let in, and how.

    air65 door drone.example.com      a link with which a password can be chosen, once

There is one password, for whoever the site belongs to. It is chosen on the site itself with a link
from this program, which works once and for a day. A new link is also the way back in for somebody
who forgot it. A browser that was let in stays so for half a year, or until there is a new password.

The folder that this is given keeps door.json: the password as scrypt left it, never as it was
typed, and the key that the browsers' passes are signed with.
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

COOKIE = "__Host-air65"  # a browser sends one of that name only over https, and to this site alone
STAYS_S = 180 * 86400.0
LINK_S = 86400.0
SHORTEST, LONGEST = 10, 200  # characters of a password
COST = {"n": 1 << 14, "r": 8, "p": 5}  # what OWASP asks of scrypt with 16 MB
FREE_TRIES = 5  # wrong passwords from one address before it has to wait
WAIT_S = 30.0  # after the next one, and twice as long after each further one
LONGEST_WAIT_S = 3600.0
MOST_TRIED = 1000  # addresses that are remembered


def kept() -> Path:
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config) / "air65"


class RefusedError(Exception):
    """Why somebody isn't let in, in words."""


def _hidden(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, **COST).hex()


def _mark(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


class Door:
    """Lets in whoever knows the password. `clock` tells the time in seconds since 1970."""

    def __init__(self, folder: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self._clock = folder / "door.json", clock
        self._lock = threading.Lock()  # also so that no two passwords are worked on at once
        self._tried: dict[
            str, tuple[int, float]
        ] = {}  # by address: how often, and when it may next

    def _told(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _keep(self, told: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.unlink(missing_ok=True)
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as to:
            json.dump(told, to)
        part.replace(self.path)

    def invite(self) -> str:
        """A code with which a password can be chosen, once. Those from before no longer count."""
        code = secrets.token_urlsafe(24)
        with self._lock:
            told = self._told()
            self._keep(told | {"code": _mark(code), "code_until": self._clock() + LINK_S})
        return code

    def choose(self, code: str, password: str) -> str:
        """Takes a new password from somebody with such a code, and gives the browser its pass."""
        if not SHORTEST <= len(password) <= LONGEST:
            raise RefusedError(f"A password has at least {SHORTEST} characters.")
        with self._lock:
            told = self._told()
            good = hmac.compare_digest(told.get("code", ""), _mark(code))
            if not good or self._clock() > told.get("code_until", 0.0):
                raise RefusedError("This link was used already, or is too old.")
            salt = secrets.token_bytes(16)
            told = {
                "salt": salt.hex(),
                "password": _hidden(password, salt),
                "key": secrets.token_hex(32),  # a new one, so that every pass from before ends
            }
            self._keep(told)
            return self._pass(told["key"])

    def enter(self, password: str, address: str) -> str:
        """Gives a browser its pass if the password is right."""
        with self._lock:
            tries, until = self._tried.get(address, (0, 0.0))
            now = self._clock()
            if now < until:
                raise RefusedError(f"Too many tries. Wait {until - now:.0f} s.")
            told = self._told()
            if "password" not in told:
                raise RefusedError("No password was chosen yet.")
            right = len(password) <= LONGEST and hmac.compare_digest(
                _hidden(password, bytes.fromhex(told["salt"])), told["password"]
            )
            if right:
                self._tried.pop(address, None)
                return self._pass(told["key"])
            self._tried.pop(address, None)
            while len(self._tried) >= MOST_TRIED:
                self._tried.pop(next(iter(self._tried)))  # the one that tried last the longest ago
            over = tries + 1 - FREE_TRIES
            wait = min(WAIT_S * 2 ** min(over, 20), LONGEST_WAIT_S) if over >= 0 else 0.0
            self._tried[address] = tries + 1, now + wait
            raise RefusedError("That is not the password.")

    def _pass(self, key: str) -> str:
        until = str(int(self._clock() + STAYS_S))
        return f"{until}.{self._signed(until, key)}"

    @staticmethod
    def _signed(until: str, key: str) -> str:
        signed = hmac.digest(bytes.fromhex(key), until.encode(), "sha256")
        return base64.urlsafe_b64encode(signed).decode().rstrip("=")

    def lets_in(self, shown: str | None) -> bool:
        """Whether what a browser shows is a pass from here that still counts."""
        until, _, signed = (shown or "").partition(".")
        key = self._told().get("key")
        if not key or not until.isascii() or not until.isdigit() or not signed.isascii():
            return False
        good = hmac.compare_digest(signed, self._signed(until, key))
        return good and self._clock() < int(until)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("site", help="the name that the site has on the internet")
    parser.add_argument("--door", type=Path, default=kept(), help="the folder of the dashboard's")
    args = parser.parse_args()
    # Behind a #, so that it is in no log of any server.
    print(f"https://{args.site}/door#{Door(args.door).invite()}")


if __name__ == "__main__":
    main()
