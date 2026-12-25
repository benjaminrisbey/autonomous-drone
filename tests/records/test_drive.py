"""The copies of flight logs in Google Drive, with a stand-in for Google."""

import json
import stat

import pytest

from air65.records.drive import FOLDER, Drive, DriveError, SignedOutError, client_of, sign_in
from google_drive import CLIENT, Google


def test_a_sign_in_waits_for_the_code_and_only_the_user_can_read_what_comes_of_it(tmp_path):
    google, shown, waited = Google(), [], []
    path = tmp_path / "air65" / "drive.json"
    sign_in(CLIENT, lambda *told: shown.append(told), path, google.send, waited.append)
    assert shown == [("there", "ABCD-EFGH")]
    assert waited == [5, 5, 10]  # it was asked to slow down
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text()) == CLIENT | {"refresh_token": "three"}


def test_a_sign_in_that_is_refused_keeps_nothing(tmp_path):
    google, path = Google(), tmp_path / "drive.json"
    google.answers = ["access_denied"]
    with pytest.raises(DriveError, match="refused"):
        sign_in(CLIENT, lambda *_: None, path, google.send, lambda _: None)
    assert not path.exists()


def test_the_file_of_a_client_is_told_from_others(tmp_path):
    path = tmp_path / "client.json"
    path.write_text(json.dumps({"installed": CLIENT | {"project_id": "p"}}), encoding="utf-8")
    assert client_of(path) == CLIENT
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Cloud Console"):
        client_of(path)


def test_files_go_into_folders_that_are_made_once_and_come_back_as_they_were(tmp_path):
    google = Google(page=2)  # so that a list comes in several parts
    path = google.signed_in(tmp_path)
    log = tmp_path / "one.jsonl"
    log.write_bytes(b"flown")
    for name in ("Passed", "Failed", "Passed"):
        drive = Drive(path, google.send)
        drive.files()
        drive.put(log, ("Track 1", name), "swift")
    folders = [one["name"] for one in google.files.values() if one["mimeType"] == FOLDER]
    assert folders == ["Air65", "Flight logs", "Track 1", "Passed", "Failed"]
    first, *_ = kept = drive.files()
    assert [one.folders[1] for one in kept] == ["Passed", "Failed", "Passed"]
    assert (first.name, first.size, first.about) == ("one.jsonl", 5, "swift")
    assert drive.get(first.id) == b"flown"


def test_it_says_why_drive_cannot_be_used(tmp_path):
    google = Google()
    with pytest.raises(SignedOutError, match="isn't connected"):
        Drive(tmp_path / "none.json", google.send).files()
    path = google.signed_in(tmp_path)
    google.takes = False
    with pytest.raises(SignedOutError, match="new sign-in"):
        Drive(path, google.send).files()
    google.up = False
    with pytest.raises(DriveError, match="can't be reached"):
        Drive(path, google.send).files()
