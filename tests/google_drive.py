"""A stand-in for Google: its sign-in with a code, and a Drive that is kept in memory."""

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from air65.records.drive import CODE, FILES, TOKEN, UPLOAD, DriveError, Reply

CLIENT = {"client_id": "one", "client_secret": "two"}
PLACE = "https://www.googleapis.com/upload/here"


class Google:
    """Answers as Google does. `send` is what a Drive is given to reach it."""

    def __init__(self, page: int = 1000) -> None:
        self.files: dict[str, dict[str, Any]] = {}  # what is known of each, by its id
        self.held: dict[str, bytes] = {}
        self.page, self.up, self.takes = page, True, True
        self.answers = ["authorization_pending", "slow_down"]  # before somebody types the code
        self._coming: dict[str, Any] = {}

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
        if address == UPLOAD:
            self._coming = json.loads(body or b"")
            return Reply(200, {"location": PLACE}, b"")
        if address == PLACE:
            return self._add(self._coming | {"mimeType": "text/plain"}, body or b"")
        url = urlsplit(address)
        if method == "POST":
            return self._add(json.loads(body or b""), b"")
        if address.startswith(FILES + "/"):
            return Reply(200, {}, self.held[unquote(url.path.rsplit("/", 1)[1])])
        begin = int(parse_qs(url.query).get("pageToken", ["0"])[0])
        end = begin + self.page
        told: dict[str, Any] = {"files": list(self.files.values())[begin:end]}
        if end < len(self.files):
            told["nextPageToken"] = str(end)
        return Reply(200, {}, json.dumps(told).encode())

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

    def _add(self, told: dict[str, Any], held: bytes) -> Reply:
        id_ = f"id{len(self.files)}"
        self.files[id_] = told | {"id": id_, "size": str(len(held))}
        self.held[id_] = held
        return Reply(200, {}, json.dumps({"id": id_}).encode())
