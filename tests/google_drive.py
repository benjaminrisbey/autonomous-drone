"""A stand-in for Google: its sign-in with a code, and a Drive that is kept in memory."""

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from air65.records.drive import CODE, FILES, FOLDER, MORE, TOKEN, UPLOAD, DriveError, Reply

CLIENT = {"client_id": "one", "client_secret": "two"}
PLACE = "https://www.googleapis.com/upload/here"


class Google:
    """Answers as Google does. `send` is what a Drive is given to reach it."""

    def __init__(self, page: int = 1000) -> None:
        self.files: dict[str, dict[str, Any]] = {}  # what is known of each, by its id
        self.held: dict[str, bytes] = {}
        self.page, self.up, self.takes = page, True, True
        self.answers = ["authorization_pending", "slow_down"]  # before somebody types the code
        self.busy = 0  # how many requests for files it turns down first
        self.cut = 0  # how many parts of files arrive only by half, before the network fails
        self._coming: list[tuple[str | None, dict[str, Any], bytes]] = []

    def signed_in(self, folder: Path) -> Path:
        path = folder / "drive.json"
        path.write_text(json.dumps(CLIENT | {"refresh_token": "three"}), encoding="utf-8")
        return path

    def send(self, method: str, address: str, headers: dict[str, str], body: bytes | None) -> Reply:
        if not self.up:
            raise DriveError("Google Drive can't be reached")
        if address in (CODE, TOKEN):
            return self._token(
                address, {k: v[0] for k, v in parse_qs((body or b"").decode()).items()}
            )
        assert headers["Authorization"] == "Bearer pass"
        if self.busy:
            self.busy -= 1
            return Reply(503, {}, b"")
        url = urlsplit(address)
        if address.startswith(UPLOAD):
            id_ = unquote(url.path.removeprefix(urlsplit(UPLOAD).path)).strip("/") or None
            assert (method == "PATCH") == (id_ is not None)
            self._coming.append((id_, json.loads(body or b""), b""))
            return Reply(200, {"location": f"{PLACE}{len(self._coming) - 1}"}, b"")
        if address.startswith(PLACE):
            return self._take(int(address.removeprefix(PLACE)), headers, body or b"")
        if method == "POST":
            return self._add(None, json.loads(body or b""), b"")
        if address.startswith(FILES + "/"):
            held = self.held[unquote(url.path.rsplit("/", 1)[1])]
            if span := headers.get("Range"):
                first, last = span.removeprefix("bytes=").split("-")
                return Reply(206, {}, held[int(first) : int(last) + 1])
            return Reply(200, {}, held)
        asked = {name: said[0] for name, said in parse_qs(url.query).items()}
        marked = "not appProperties" not in asked["q"]
        there = [
            one
            for one in self.files.values()
            if one["mimeType"] == FOLDER or marked == ("appProperties" in one)
        ]
        begin = int(asked.get("pageToken", "0"))
        end = begin + self.page
        told: dict[str, Any] = {"files": there[begin:end]}
        if end < len(there):
            told["nextPageToken"] = str(end)
        return Reply(200, {}, json.dumps(told).encode())

    def _take(self, number: int, headers: dict[str, str], part: bytes) -> Reply:
        """A part of a file that is being sent."""
        id_, told, held = self._coming[number]
        if headers.get("Content-Range", "").startswith("bytes */"):  # how much arrived
            return Reply(MORE, {"range": f"bytes=0-{len(held) - 1}"} if held else {}, b"")
        if self.cut:
            self.cut -= 1
            self._coming[number] = id_, told, held + part[: len(part) // 2]
            raise DriveError("Google Drive can't be reached")
        held += part
        self._coming[number] = id_, told, held
        if span := headers.get("Content-Range"):
            assert span.startswith(f"bytes {len(held) - len(part)}-{len(held) - 1}/")
            if len(held) < int(span.rsplit("/", 1)[1]):
                return Reply(MORE, {"range": f"bytes=0-{len(held) - 1}"}, b"")
        return self._add(id_, {"mimeType": "text/plain"} | told, held)

    def _token(self, address: str, asked: dict[str, str]) -> Reply:
        if address == CODE:
            told = {"device_code": "d", "user_code": "ABCD-EFGH", "expires_in": 1800, "interval": 5}
            return Reply(200, {}, json.dumps(told | {"verification_url": "there"}).encode())
        if "device_code" in asked:
            if self.answers:
                return Reply(400, {}, json.dumps({"error": self.answers.pop(0)}).encode())
            return Reply(200, {}, b'{"access_token": "pass", "refresh_token": "three"}')
        if not self.takes:
            return Reply(400, {}, b'{"error": "invalid_grant"}')
        return Reply(200, {}, b'{"access_token": "pass", "expires_in": 3600}')

    def _add(self, id_: str | None, told: dict[str, Any], held: bytes) -> Reply:
        """A new file or folder, or what is new of the one with that id."""
        id_ = id_ or f"id{len(self.files)}"
        md5 = hashlib.md5(held, usedforsecurity=False).hexdigest()
        self.files[id_] = self.files.get(id_, {}) | told | {"id": id_, "size": str(len(held))}
        if told["mimeType"] != FOLDER:
            self.files[id_]["md5Checksum"] = md5
        self.held[id_] = held
        return Reply(200, {}, json.dumps({"id": id_, "md5Checksum": md5}).encode())
