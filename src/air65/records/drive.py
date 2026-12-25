"""Copies of flight logs in Google Drive, in folders, and back from there.

Google lets this program see only the files that it put there itself, and nothing else of the
Drive. It never deletes or shares any. Whoever owns the Drive signs in once, on any device: Google
shows a page that asks for a short code, which sign_in() gives. What Google hands out then is kept
in a file of the user's own, outside the repository.

Google asks every program to be made known first, in its Cloud Console: "Flight logs" in the README
says how. All that takes is a client of the kind "TVs and Limited Input devices".
"""

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

TOP = "Air65 flight logs"  # the folder in Drive that has them all
SCOPE = "https://www.googleapis.com/auth/drive.file"  # only what this program put there
CODE, TOKEN = "https://oauth2.googleapis.com/device/code", "https://oauth2.googleapis.com/token"
FILES = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id"
FOLDER = "application/vnd.google-apps.folder"
BY_CODE = "urn:ietf:params:oauth:grant-type:device_code"
PATIENCE_S = 60.0
EARLY_S = 120.0  # a pass is asked for anew this long before it runs out


class DriveError(Exception):
    """Why Google Drive can't be used now, in words."""


class SignedOutError(DriveError):
    """Nobody has signed in, or Google no longer takes it."""


class Reply(NamedTuple):
    status: int
    headers: dict[str, str]  # their names in small letters
    body: bytes

    def told(self) -> dict[str, Any]:
        try:
            said = json.loads(self.body)
        except ValueError:
            return {}
        return said if isinstance(said, dict) else {}


# Sends a request, given its method, address, headers and body.
type Send = Callable[[str, str, dict[str, str], bytes | None], Reply]


def send(method: str, address: str, headers: dict[str, str], body: bytes | None) -> Reply:
    """Raises DriveError if nothing comes back."""
    asked = urllib.request.Request(address, body, headers, method=method)  # noqa: S310  https, above
    try:
        with urllib.request.urlopen(asked, timeout=PATIENCE_S) as answer:  # noqa: S310
            said = {name.lower(): value for name, value in answer.headers.items()}
            return Reply(answer.status, said, answer.read())
    except urllib.error.HTTPError as error:
        with error:
            return Reply(error.code, {}, error.read())
    except (OSError, ValueError) as error:
        raise DriveError("Google Drive can't be reached") from error


def secrets() -> Path:
    """The file that has what Google handed out."""
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config) / "air65" / "drive.json"


def _keep(path: Path, told: dict[str, str]) -> None:
    """So that only this user can read it, from its first moment on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as to:
        json.dump(told, to)
    part.replace(path)


def client_of(path: Path) -> dict[str, str]:
    """The program's name and password at Google, from the file that the Cloud Console gives.
    ValueError if it is another file."""
    try:
        told = json.loads(path.read_text(encoding="utf-8"))
        told = told.get("installed") or told.get("web") or told
        return {name: str(told[name]) for name in ("client_id", "client_secret")}
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            f"{path.name} isn't the file of a client from the Cloud Console"
        ) from error


def _form(**values: str) -> bytes:
    return urllib.parse.urlencode(values).encode()


def sign_in(
    client: dict[str, str],
    show: Callable[[str, str], None],
    path: Path | None = None,
    send: Send = send,
    wait: Callable[[float], None] = time.sleep,
) -> None:
    """Has somebody sign in: `show` is given the address of Google's page and the code to type
    there. Comes back once that is done, and raises DriveError if it isn't."""
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    reply = send("POST", CODE, form, _form(client_id=client["client_id"], scope=SCOPE))
    asked = reply.told()
    if reply.status != 200:
        raise DriveError(f"Google doesn't take this client: {asked.get('error', reply.status)}")
    show(asked.get("verification_url", "https://www.google.com/device"), asked["user_code"])
    every, left = float(asked.get("interval", 5)), float(asked["expires_in"])
    while left > 0:
        wait(every)
        left -= every
        body = _form(**client, device_code=asked["device_code"], grant_type=BY_CODE)
        said = send("POST", TOKEN, form, body).told()
        if "refresh_token" in said:
            _keep(path or secrets(), client | {"refresh_token": said["refresh_token"]})
            return
        why = said.get("error")
        if why == "slow_down":
            every += 5
        elif why != "authorization_pending":
            raise DriveError("access was refused" if why == "access_denied" else f"Google: {why}")
    raise DriveError("nobody typed the code in time")


@dataclass(frozen=True)
class Kept:
    """A file in Drive."""

    id: str
    name: str
    size: int
    folders: tuple[str, ...]  # under TOP, the outermost first
    about: str


class Drive:
    """The Drive of whoever signed in."""

    def __init__(self, path: Path | None = None, send: Send = send) -> None:
        self._path, self._send = path or secrets(), send
        self._pass, self._until = "", 0.0
        self._lock = threading.Lock()
        self._folders: dict[tuple[str, ...], str] = {}  # the id of each, by its path

    @property
    def signed_in(self) -> bool:
        return self._path.is_file()

    def _allowed(self) -> dict[str, str]:
        """The header that lets a request in."""
        with self._lock:
            if time.monotonic() > self._until:
                try:
                    kept = json.loads(self._path.read_text(encoding="utf-8"))
                    body = _form(**kept, grant_type="refresh_token")
                except (OSError, ValueError, TypeError) as error:
                    raise SignedOutError("Google Drive isn't connected yet") from error
                form = {"Content-Type": "application/x-www-form-urlencoded"}
                reply = self._send("POST", TOKEN, form, body)
                told = reply.told()
                if told.get("error") in ("invalid_grant", "invalid_client", "deleted_client"):
                    raise SignedOutError("Google wants a new sign-in for Drive")
                if "access_token" not in told:
                    raise DriveError(f"Google Drive answered {reply.status}")
                self._pass = told["access_token"]
                self._until = time.monotonic() + float(told["expires_in"]) - EARLY_S
            return {"Authorization": f"Bearer {self._pass}"}

    def _ask(
        self, method: str, address: str, body: bytes | None = None, kind: str = "application/json"
    ) -> Reply:
        headers = self._allowed() | ({"Content-Type": kind} if body is not None else {})
        reply = self._send(method, address, headers, body)
        if reply.status >= 400:
            if reply.status == 401:
                self._until = 0.0
            why = reply.told().get("error")
            reasons = why.get("errors") if isinstance(why, dict) else None
            if reasons and reasons[0].get("reason") == "storageQuotaExceeded":
                raise DriveError("Google Drive is full")
            raise DriveError(f"Google Drive answered {reply.status}")
        return reply

    def _all(self) -> list[dict[str, Any]]:
        found, page = [], ""
        while True:
            query = {
                "q": "trashed = false",
                "fields": "nextPageToken,files(id,name,parents,mimeType,size,description)",
                "pageSize": "1000",
                "orderBy": "createdTime",
            } | ({"pageToken": page} if page else {})
            told = self._ask("GET", f"{FILES}?{urllib.parse.urlencode(query)}").told()
            found += told.get("files", [])
            if not (page := told.get("nextPageToken", "")):
                return found

    def files(self) -> list[Kept]:
        """Every file under TOP that this program put there, wherever it was moved to since."""
        every = self._all()
        folders = {one["id"]: one for one in every if one["mimeType"] == FOLDER}

        def way(one: dict[str, Any]) -> tuple[str, ...]:
            names: list[str] = []
            while (above := (one.get("parents") or [""])[0]) in folders and len(names) < 9:
                one = folders[above]
                names.insert(0, one["name"])
            return tuple(names)

        self._folders = {}
        for id_, one in folders.items():
            self._folders.setdefault((*way(one), one["name"]), id_)
        out = []
        for one in every:
            if one["mimeType"] != FOLDER:
                where = way(one)
                where = where[1:] if where[:1] == (TOP,) else where
                size, about = int(one.get("size", 0)), one.get("description", "")
                out.append(Kept(one["id"], one["name"], size, where, about))
        return out

    def _folder(self, path: tuple[str, ...]) -> str:
        """The id of that folder, which is made if it isn't there. Call files() before."""
        if path not in self._folders:
            told: dict[str, Any] = {"name": path[-1], "mimeType": FOLDER}
            if len(path) > 1:
                told["parents"] = [self._folder(path[:-1])]
            made = self._ask("POST", f"{FILES}?fields=id", json.dumps(told).encode()).told()
            self._folders[path] = made["id"]
        return self._folders[path]

    def put(self, path: Path, folders: tuple[str, ...], about: str = "") -> None:
        """Copies a file into that folder under TOP. It is there once all of it is. Call files()
        before, which finds the folders."""
        told = {"name": path.name, "parents": [self._folder((TOP, *folders))], "description": about}
        place = self._ask("POST", UPLOAD, json.dumps(told).encode()).headers.get("location")
        if not place:
            raise DriveError("Google Drive didn't say where to send a file")
        self._ask("PUT", place, path.read_bytes(), "application/octet-stream")

    def get(self, id_: str) -> bytes:
        """What is in a file."""
        return self._ask("GET", f"{FILES}/{urllib.parse.quote(id_, safe='')}?alt=media").body
