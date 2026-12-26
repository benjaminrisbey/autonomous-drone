"""A batch from here to Modal and back. In place of Modal's library is one whose disk is a folder of
this machine and whose functions run here, as Modal would start them, when they are told to."""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import modal
import pytest

from air65.clusters import batch, modal_far
from air65.clusters import modal as program
from air65.clusters.far import UnreachableError
from air65.clusters.modal import an_update_s, compare, fetch, line, send, stop
from air65.clusters.modal_far import ModalFar, app_for
from air65.clusters.modal_site import CARDS, ModalSite
from air65.clusters.record import FINISHED, RUNNING, STOPPED, WAITING, Record
from air65.clusters.site import RefusedError
from air65.clusters.telling import HOST, KEY, PLACE, TO, Telling
from air65.dashboard.runs import Runs

ROOT = Path(__file__).resolve().parents[2]


class Disk:
    """A folder in place of a Volume."""

    def __init__(self, folder: Path):
        self.folder = folder

    @contextlib.contextmanager
    def batch_upload(self, force: bool):
        assert force
        yield SimpleNamespace(
            put_directory=lambda here, there: shutil.copytree(
                here, f"{self.folder}{there}", dirs_exist_ok=True
            )
        )

    def listdir(self, path: str) -> list[Any]:
        if not (self.folder / path).exists():
            raise modal.exception.NotFoundError(path)
        return [
            SimpleNamespace(
                path=str(each.relative_to(self.folder)),
                mtime=int(each.stat().st_mtime),
                size=each.stat().st_size,
            )
            for each in (self.folder / path).iterdir()
        ]

    def read_file(self, path: str):
        yield (self.folder / path).read_bytes()


class Account:
    """What our account on Modal has: a disk, apps and calls."""

    def __init__(self, folder: Path):
        self.disk = Disk(folder)
        self.apps: dict[str, dict[str, Any]] = {}  # what each function was asked to have
        self.calls: dict[str, tuple[str, str, float]] = {}
        self.over: dict[str, BaseException | int] = {}

    def spawn(self, name: str, code: str, most_hours: float, _: str) -> Any:
        self.calls[call := f"fc-{len(self.calls) + 1}"] = (name, code, most_hours)
        return SimpleNamespace(object_id=call)

    def call(self, name: str) -> Any:
        def get(timeout: float) -> int:
            assert timeout == 0
            over = self.over.get(name)
            if over is None:
                raise modal.exception.TimeoutError
            if isinstance(over, BaseException):
                raise over
            return over

        def cancel() -> None:
            self.over[name] = modal.exception.InputCancellation()

        return SimpleNamespace(get=get, cancel=cancel)

    def job(self, call: str) -> subprocess.Popen[bytes]:
        """Starts what `train` starts for this call."""
        name, code, most_hours = self.calls[call]
        folder = self.disk.folder
        line = [sys.executable, "-m", "air65", "cluster-job", name]
        return subprocess.Popen(
            [*line, f"--job={call}", f"--most-hours={most_hours}"],
            cwd=folder,
            env=os.environ | {"PYTHONPATH": f"{folder}/versions/{code}/src"},
        )

    def work(self) -> None:
        """Runs all that waits."""
        for call in self.calls:
            if call not in self.over:
                self.over[call] = self.job(call).wait()


@pytest.fixture
def account(tmp_path, monkeypatch) -> Account:
    ours = Account(tmp_path / "disk")

    def app(name: str) -> Any:
        def function(**asked: Any) -> Any:
            ours.apps[name] = asked
            return lambda train: train

        return SimpleNamespace(function=function, deploy=lambda: None)

    monkeypatch.setattr(
        modal_far,
        "modal",
        SimpleNamespace(
            App=app,
            Image=modal.Image,
            Secret=modal.Secret,
            Volume=SimpleNamespace(from_name=lambda *_, **__: ours.disk),
            Function=SimpleNamespace(from_name=lambda *_: SimpleNamespace(spawn=ours.spawn)),
            FunctionCall=SimpleNamespace(from_id=ours.call),
            enable_output=contextlib.nullcontext,
            exception=modal.exception,
        ),
    )
    return ours


@pytest.fixture
def small(tmp_path) -> Path:
    """A batch of two."""
    path = tmp_path / "try.toml"
    path.write_text(
        'program = "train-circuit"\nseeds = [1, 2]\n[options]\ncircuits = ["track1"]\nupdates = 40',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def far(account) -> ModalFar:
    assert account
    return ModalFar(ModalSite(card="A10"))


def states(far, tmp_path) -> dict[str, str]:
    seen = fetch(far, tmp_path / "machines", None)
    return {name: seen.state(name)[0] for name in seen.records}


def begun(account, name: str) -> None:
    log, end = account.disk.folder / f"runs/{name}.log", time.monotonic() + 30
    while not log.exists() or " update " not in log.read_text(encoding="utf-8"):
        assert time.monotonic() < end, "the training has not begun"
        time.sleep(0.02)


def test_a_batch_runs_there_and_comes_back(far, account, code, small, tmp_path):
    assert states(far, tmp_path) == {}
    assert len(send(far, batch.read(small), code).start) == 2
    assert states(far, tmp_path) == {"try-s1": WAITING, "try-s2": WAITING}
    account.work()
    assert states(far, tmp_path) == {"try-s1": FINISHED, "try-s2": FINISHED}
    here = tmp_path / "machines" / "modal"
    assert json.loads((here / "try-s1.pt").read_text())["updates"] == 40
    told = json.loads((here / "machine.json").read_text(encoding="utf-8"))
    assert told["name"] == "Modal"
    assert told["runs"]["try-s1"]["job"] == "fc-1"
    said = line(far.site, far.look(), "try-s1", here)
    assert "finished" in said and "on A10, about $0.0" in said and "s an update" in said
    assert not send(far, batch.read(small), code).start  # it is all through


def test_what_a_card_is_asked_for(far, account, code, small, tmp_path):
    send(far, batch.read(small), code)
    asked = account.apps["air65-a10"]
    assert (asked["gpu"], asked["max_containers"], asked["retries"]) == ("A10", 2, 0)
    assert asked["single_use_containers"]
    assert 3600 < asked["timeout"] < 24 * 3600
    assert not asked["secrets"]
    send(
        ModalFar(ModalSite(card="L4", tells="air65-site")),
        batch.read(small.rename(tmp_path / "other.toml"))[:1],
        code,
    )
    assert len(account.apps["air65-l4"]["secrets"]) == 1


def test_a_training_goes_on_when_modal_takes_its_machine_away(far, account, code, small, tmp_path):
    send(far, batch.read(small), code)
    first = account.job("fc-1")
    begun(account, "try-s1")
    assert states(far, tmp_path)["try-s1"] == RUNNING
    first.send_signal(signal.SIGTERM)
    first.wait()
    assert states(far, tmp_path)["try-s1"] == WAITING  # its call isn't over
    account.work()
    assert states(far, tmp_path)["try-s1"] == FINISHED
    log = (account.disk.folder / "runs/try-s1.log").read_text(encoding="utf-8")
    assert "resuming after" in log


def test_the_dashboard_shows_a_training_there_while_it_runs(far, account, code, small, tmp_path):
    send(far, batch.read(small), code)
    first = account.job("fc-1")
    begun(account, "try-s1")
    fetch(far, tmp_path / "machines", 60.0)
    # Later than any file, whose times are whole seconds there.
    runs = {run.name: run for run in Runs([tmp_path]).look(time.time() + 1.0, {})}
    assert (runs["try-s1"].alive, runs["try-s2"].alive) == (True, False)
    assert runs["try-s1"].queued == RUNNING and runs["try-s2"].queued == WAITING
    assert (there := runs["try-s1"].far) and there.name == "Modal"
    first.terminate()
    first.wait()


def test_a_training_tells_the_site_of_itself(far, account, code, small, tmp_path, monkeypatch):
    if not shutil.which("rsync"):
        pytest.skip("rsync is not installed")
    site = tmp_path / "site"
    (there := site / "machines/modal").mkdir(parents=True)
    for name, told in ((TO, f"{there}/"), (KEY, "a key"), (HOST, "a host"), (PLACE, "Modal")):
        monkeypatch.setenv(name, told)
    send(far, batch.read(small), code)
    fetch(far, there.parent, 60.0)  # the last that the computer at home could bring
    first = account.job("fc-1")
    begun(account, "try-s1")
    end = time.monotonic() + 30
    while not (there / "try-s1/machine.json").exists():
        assert time.monotonic() < end, "it has told nothing"
        time.sleep(0.02)
    runs = {run.name: run for run in Runs([site]).look(time.time() + 1.0, {})}
    assert runs["try-s1"].queued == RUNNING and runs["try-s2"].queued == WAITING
    first.wait()
    later = time.time() + 3600.0
    runs = {run.name: run for run in Runs([site]).look(later, {})}
    assert runs["try-s1"].state(later) == "finished" and runs["try-s1"].log.steps
    assert (there / "try-s1/try-s1.pt").exists() and (there / "try-s1/try-s1.progress").exists()
    assert not {"key", "host"} & {path.name for path in site.rglob("*")}


def test_a_site_that_cannot_be_reached_holds_nothing_up(far, account, code, small, monkeypatch):
    for name, told in ((TO, "/no/where/"), (KEY, "a key"), (HOST, "a host"), (PLACE, "Modal")):
        monkeypatch.setenv(name, told)
    send(far, batch.read(small)[:1], code)
    account.work()
    assert far.look().state("try-s1")[0] == FINISHED


def test_a_training_does_not_see_the_key(tmp_path):
    told = {TO: "a", KEY: "b", HOST: "c", PLACE: "Modal", "PATH": "/bin"}
    assert Telling.of("a", tmp_path, told) and told == {"PATH": "/bin"}
    assert Telling.of("a", tmp_path, told) is None


def test_a_training_that_takes_too_long_is_ended(far, account, code, small):
    short = ModalFar(far.site.but(None, 1.5 / 3600))
    send(short, batch.read(small)[:1], code)
    account.work()
    state, why = short.look().state("try-s1")
    assert (state, "the most it was allowed" in why) == (STOPPED, True)
    text = (account.disk.folder / "runs/try-s1.job").read_text(encoding="utf-8")
    assert 1.5 <= Record.read(text).trained_s < 10
    learned = json.loads((account.disk.folder / "runs/try-s1.progress").read_text())["updates"]
    assert 0 < learned < 40
    assert [record.name for record in send(far, batch.read(small)[:1], code).start] == ["try-s1"]


def test_some_can_be_ended(far, account, code, small, tmp_path, capsys):
    send(far, batch.read(small), code)
    stop(far, ["try-s1"])
    assert "Ended: try-s1." in capsys.readouterr().out
    assert states(far, tmp_path)["try-s2"] == WAITING
    assert "try-s1" not in far.look().queue
    with pytest.raises(RefusedError, match="no training called other"):
        stop(far, ["other"])
    assert len(account.calls) == 2


@pytest.mark.parametrize(
    "ended",
    [modal.exception.FunctionTimeoutError(), modal.exception.OutputExpiredError(), OSError()],
)
def test_a_call_that_is_over_is_not_waited_for(far, account, code, small, ended):
    send(far, batch.read(small), code)
    account.over["fc-1"] = ended
    assert list(far.look().queue) == ["try-s2"]


def test_the_same_trainings_on_several_cards(account, code, small, monkeypatch):
    monkeypatch.setattr(program.Code, "here", lambda: code)
    site = ModalSite(most_hours=0.3)
    compare(site, small, ["A10", "L4"])
    assert set(account.apps) == {"air65-a10", "air65-l4"}
    assert [name for name, *_ in account.calls.values()] == [
        f"try-s{seed}-{card}" for card in ("a10", "l4") for seed in (1, 2)
    ]
    with pytest.raises(RefusedError, match=r"could cost \$\d+\.\d\d"):
        compare(ModalSite(), small, ["A100-80GB", "H100"])


def test_nothing_is_sent_that_may_cost_too_much(account, code, small):
    far = ModalFar(ModalSite(card="H100", most_dollars=8))
    with pytest.raises(RefusedError, match=r"could cost \$8\.80, and most_dollars is \$8\.00"):
        send(far, batch.read(small), code)
    assert not account.calls
    assert not account.disk.folder.exists()


def test_who_is_not_logged_in_is_told_how(far, account, monkeypatch):
    def refuse(_: str) -> None:
        raise modal.exception.AuthError("Token missing")

    monkeypatch.setattr(account.disk, "listdir", refuse)
    with pytest.raises(UnreachableError, match="modal setup"):
        far.look()


def test_a_record_that_is_just_being_written_is_read_again(far, account, code, small, monkeypatch):
    send(far, batch.read(small), code)
    monkeypatch.setattr(modal_far, "TRY_AGAIN_S", 0.0)
    usual, empty = account.disk.read_file, ["runs/try-s1.job"] * 3
    monkeypatch.setattr(
        account.disk,
        "read_file",
        lambda path: iter((empty.pop() and b"",)) if path in empty else usual(path),
    )
    assert set(far.look().records) == {"try-s1", "try-s2"}
    empty += ["runs/try-s1.job"] * 4
    with pytest.raises(UnreachableError, match=r"try-s1\.job can't be read"):
        far.look()


def test_the_function_needs_nothing_from_here(tmp_path, monkeypatch):
    """Modal unpacks it where there is no air65 to import. There it starts the training with the
    code of its commit, and ends it when Modal interrupts."""
    sent: list[Any] = []

    class App(modal.App):
        @override
        def function(self, **asked: Any) -> Any:
            usual = super().function(**asked)
            return lambda train: (sent.append(train), usual(train))[1]

    monkeypatch.setattr(modal, "App", App)
    app_for(ModalSite(), ROOT, "3.12", modal.Volume.from_name("x"))
    from modal._serialization import serialize

    (tmp_path / "train").write_bytes(serialize(sent[0]))
    package = tmp_path / "versions/c0de/src/air65"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "__main__.py").write_text(
        "import pathlib, signal, sys, time\n"
        "def end(*_):\n    pathlib.Path('ended').touch()\n    sys.exit(1)\n"
        "signal.signal(signal.SIGTERM, end)\n"
        "pathlib.Path('told').write_text(' '.join(sys.argv[1:]))\n"
        "pathlib.Path('runs').mkdir()\n"
        "open('runs/a.log', 'w').write('update 1\\n')\n"
        "time.sleep(60)\n"
    )
    # Tests that run in the background are deaf to an interrupt, and so is all that they start.
    # On Modal nothing is.
    program = (
        "import pickle, signal, sys, modal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "sys.modules['air65'] = None\n"
        "modal.current_function_call_id = lambda: 'fc-7'\n"
        f"pickle.load(open('train', 'rb'))('a', 'c0de', 0.5, {str(tmp_path)!r})\n"
    )
    with (tmp_path / "shown").open("wb") as shown:
        running = subprocess.Popen([sys.executable, "-c", program], cwd=tmp_path, stdout=shown)
    end = time.monotonic() + 30
    while (tmp_path / "shown").read_text() != "update 1\n":
        assert running.poll() is None and time.monotonic() < end
        time.sleep(0.02)
    running.send_signal(signal.SIGINT)
    assert running.wait() != 0
    assert (tmp_path / "told").read_text() == "cluster-job a --job=fc-7 --most-hours=0.5"
    assert (tmp_path / "ended").exists()


def test_what_a_settings_file_may_say(tmp_path):
    assert ModalSite.read(ROOT / "modal.example.toml") == ModalSite()
    path = tmp_path / "my-modal.toml"
    for wrong, said in {
        'card = "4090"': "has to be one of",
        "most_hours = 24": "23 at most",
        "most_dollars = 0": "more than 0",
        'at_once = "2"': "should be a int",
        "token = 1": "means nothing",
    }.items():
        path.write_text(wrong)
        with pytest.raises(RefusedError, match=said):
            ModalSite.read(path)


def test_what_a_training_costs():
    site = ModalSite()
    assert site.dollars(3600) == pytest.approx(3.50, abs=0.01)
    assert site.dollars(3600, "A10") == pytest.approx(1.10, abs=0.01)
    assert site.card in CARDS


def test_how_long_an_update_takes():
    lines = "".join(f"{10 + 5 * n:5} s  update {2 * n:5}   1.0 M\n" for n in range(1, 9))
    assert an_update_s(lines) == 2.5
    assert an_update_s("resuming after 3 s, update 1\n" + lines) == 2.5
    assert an_update_s(lines[:60]) is None


def test_the_trial_is_a_batch(monkeypatch, capsys):
    asked = ["air65", "send", str(ROOT / "modal.example.toml"), str(ROOT / "modal-trial.toml")]
    monkeypatch.setattr(sys, "argv", [*asked, "--show", "--card=A10", "--hours=0.3"])
    program.main()
    assert "They can cost $0.33 at most." in capsys.readouterr().out
