"""Files of this project in Google Drive, in folders, and back from there.

All of them are in one folder, "Air65": the flight logs in a folder of their own, and beside it what
store.py keeps there.

Google lets this program see only the files that it put there itself, and nothing else of the
Drive. It never deletes or shares any. Whoever owns the Drive signs in once, on any device: Google
shows a page that asks for a short code, which sign_in() gives. What Google hands out then is kept
in a file of the user's own, outside the repository.

Google asks every program to be made known first, in its Cloud Console: "Flight logs" in the README
says how. All that takes is a client of the kind "TVs and Limited Input devices".
"""

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

HOME = "Air65"  # the folder in Drive that has everything
LOGS = (HOME, "Flight logs")
SCOPE = "https://www.googleapis.com/auth/drive.file"  # only what this program put there
CODE, TOKEN = "https://oauth2.googleapis.com/device/code", "https://oauth2.googleapis.com/token"
FILES = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
RESUMABLE = "?uploadType=resumable&fields=id,md5Checksum"
FOLDER = "application/vnd.google-apps.folder"
BY_CODE = "urn:ietf:params:oauth:grant-type:device_code"
PATIENCE_S = 180.0  # in which a part has to be sent, also while others are sent too
EARLY_S = 120.0  # a pass is asked for anew this long before it runs out
PART = 8 << 20  # bytes that are sent or fetched at once; Google wants a multiple of 256 kB
MORE = 308  # Google's answer to a part that isn't the last one
DEEPEST = 30  # folders in one another
BUSY = (429, 500, 502, 503, 504)
WAITS_S = (1.0, 4.0, 15.0)  # before each new try when Google is busy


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
            said = {name.lower(): value for name, value in error.headers.items()}
            return Reply(error.code, said, error.read())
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
    folders: tuple[str, ...]  # under the folder that was asked for, the outermost first
    about: str = ""
    md5: str = ""
    changed: float = 0.0  # when what is in it was last written, in seconds since 1970


def md5_of(path: Path) -> str:
    """What Google tells of a file too, to compare the two."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


class Drive:
    """The Drive of whoever signed in, and in it one folder with all that is below it. Files with
    `mark` are told from those without, so that a list of one kind needn't wait for the other."""

    def __init__(
        self,
        path: Path | None = None,
        send: Send = send,
        top: tuple[str, ...] = LOGS,
        mark: str = "",
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        self._path, self._send, self._wait = path or secrets(), send, wait
        self._top, self._mark = top, mark
        self._pass, self._until = "", 0.0
        self._lock, self._making = threading.Lock(), threading.RLock()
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
        self,
        method: str,
        address: str,
        body: bytes | None = None,
        kind: str = "application/json",
        **more: str,
    ) -> Reply:
        """Asks again after a while if Google is busy. `more` are further headers."""
        for wait in (*WAITS_S, None):
            headers = self._allowed() | {
                name.replace("_", "-"): said for name, said in more.items()
            }
            headers |= {"Content-Type": kind} if body is not None else {}
            reply = self._send(method, address, headers, body)
            if reply.status < 400:
                return reply
            if reply.status == 401:
                self._until = 0.0
            why = reply.told().get("error")
            reasons = why.get("errors") if isinstance(why, dict) else None
            reason = str(reasons[0].get("reason")) if reasons else ""
            if reason == "storageQuotaExceeded":
                raise DriveError("Google Drive is full")
            if wait is None or not (reply.status in BUSY or "ateLimitExceeded" in reason):
                break
            self._wait(wait)
        raise DriveError(f"Google Drive answered {reply.status}")

    def _all(self) -> list[dict[str, Any]]:
        """All folders, and the files with this mark, or those without any."""
        marked = f"appProperties has {{ key='air65' and value='{self._mark or 'files'}' }}"
        found, page = [], ""
        while True:
            query = {
                "q": f"trashed = false and (mimeType = '{FOLDER}' or "
                f"{'' if self._mark else 'not '}{marked})",
                "fields": "nextPageToken,files(id,name,parents,mimeType,size,description,"
                "md5Checksum,modifiedTime)",
                "pageSize": "1000",
                "orderBy": "createdTime",
            } | ({"pageToken": page} if page else {})
            told = self._ask("GET", f"{FILES}?{urllib.parse.urlencode(query)}").told()
            found += told.get("files", [])
            if not (page := told.get("nextPageToken", "")):
                return found

    def files(self) -> list[Kept]:
        """Every such file that this program put there. The folder they are in may have been moved
        since: what counts is its name."""
        every = self._all()
        folders = {one["id"]: one for one in every if one["mimeType"] == FOLDER}

        def way(one: dict[str, Any]) -> tuple[str, ...]:
            names: list[str] = []
            while (above := (one.get("parents") or [""])[0]) in folders and len(names) < DEEPEST:
                one = folders[above]
                names.insert(0, one["name"])
            top = self._top[-1]
            return (*self._top, *names[names.index(top) + 1 :]) if top in names else tuple(names)

        found: dict[tuple[str, ...], str] = {}
        for id_, one in folders.items():
            inside = way(one)
            top = one["name"] == self._top[-1] and inside[: len(self._top)] != self._top
            found.setdefault(self._top if top else (*inside, one["name"]), id_)
        with self._making:
            self._folders = found
        out = []
        for one in every:
            if one["mimeType"] != FOLDER:
                where = way(one)
                if where[: len(self._top)] == self._top:
                    where = where[len(self._top) :]
                written = one.get("modifiedTime")
                out.append(
                    Kept(
                        one["id"],
                        one["name"],
                        int(one.get("size", 0)),
                        where,
                        one.get("description", ""),
                        one.get("md5Checksum", ""),
                        datetime.fromisoformat(written).timestamp() if written else 0.0,
                    )
                )
        return out

    def _folder(self, path: tuple[str, ...]) -> str:
        """The id of that folder, which is made if it isn't there. Call files() before."""
        with self._making:
            if path not in self._folders:
                told: dict[str, Any] = {"name": path[-1], "mimeType": FOLDER}
                if len(path) > 1:
                    told["parents"] = [self._folder(path[:-1])]
                made = self._ask("POST", f"{FILES}?fields=id", json.dumps(told).encode()).told()
                self._folders[path] = made["id"]
            return self._folders[path]

    def put(
        self, path: Path, folders: tuple[str, ...], about: str = "", instead: str | None = None
    ) -> str:
        """Copies a file into that folder, or puts it in the place of the file with the id
        `instead`. It is there once all of it is. Gives the md5 of what arrived. Call files()
        before, which finds the folders."""
        stat = path.stat()
        written = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()
        told: dict[str, Any] = {"modifiedTime": written}
        if instead is None:
            told |= {"name": path.name, "parents": [self._folder((*self._top, *folders))]}
            told |= {"description": about} if about else {}
            told |= {"appProperties": {"air65": self._mark}} if self._mark else {}
        address = UPLOAD + (f"/{urllib.parse.quote(instead, safe='')}" if instead else "")
        method = "PATCH" if instead else "POST"
        place = self._ask(method, address + RESUMABLE, json.dumps(told).encode()).headers
        if not place.get("location"):
            raise DriveError("Google Drive didn't say where to send a file")
        return self._fill(place["location"], path, stat.st_size).told().get("md5Checksum", "")

    def _fill(self, place: str, path: Path, size: int) -> Reply:
        """Sends what is in a file, a part at a time."""
        kind, at, waits = "application/octet-stream", 0, list(WAITS_S)
        if not size:
            return self._ask("PUT", place, b"", kind)
        with path.open("rb") as file:
            while True:
                file.seek(at)
                part = file.read(min(PART, size - at))
                if not part:
                    raise DriveError(f"{path.name} changed while it was sent")
                span = f"bytes {at}-{at + len(part) - 1}/{size}"
                try:
                    reply = self._ask("PUT", place, part, kind, Content_Range=span)
                except DriveError:
                    if not waits:
                        raise
                    self._wait(waits.pop(0))  # and then it says how much of it arrived
                    reply = self._ask("PUT", place, b"", kind, Content_Range=f"bytes */{size}")
                if reply.status != MORE:
                    return reply
                took = reply.headers.get("range", "")  # such as bytes=0-99, or none if nothing
                at = int(took.rsplit("-", 1)[1]) + 1 if took else 0

    def get(self, id_: str) -> bytes:
        """What is in a file."""
        return self._ask("GET", self._content(id_)).body

    def _content(self, id_: str) -> str:
        return f"{FILES}/{urllib.parse.quote(id_, safe='')}?alt=media"

    def fetch(self, one: Kept, path: Path) -> None:
        """Has a file here, a part at a time, as old as it is in Drive. What is at `path` stays as
        it is until all has arrived."""
        path.parent.mkdir(parents=True, exist_ok=True)
        coming = path.with_name(path.name + ".part")
        try:
            with coming.open("wb") as to:
                for at in range(0, one.size, PART):
                    end = min(at + PART, one.size) - 1
                    address = self._content(one.id)
                    to.write(self._ask("GET", address, Range=f"bytes={at}-{end}").body)
            if one.md5 and md5_of(coming) != one.md5:
                raise DriveError(f"{one.name} didn't arrive whole")
            if one.changed:
                os.utime(coming, (one.changed, one.changed))
            coming.replace(path)
        finally:
            coming.unlink(missing_ok=True)
