"""What a training was told to do, read back from the settings it saved and said in plain words.

A training saves repr() of its settings, such as Lesson(circuits=('track1',), updates=1500, ...),
so that it can only be resumed with the same. Here that text is read without running any of it.
"""

import ast
import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import PurePath
from typing import Any

from air65.clusters.record import GIVEN
from air65.physics.timing import STICK_HZ
from air65.tracks.layouts import OWN, about, names, short
from air65.training.figures import LAST_SPREAD

from .words import listed, percent

FRAME_MS = 1000 / STICK_HZ
UNNAMED = "unnamed"  # the key for what an older training saved without saying what it is
UNSEEN = "unseen"  # what train_circuit.py calls its test on made-up tracks it never trained on
_PATHS = ("PosixPath", "WindowsPath", "Path")
# What train_joints.py saves, in its order. After these come its files of real pictures.
_DETECTOR = ("minutes", "batch", "seed", "pictures", "carry_on")
# And what a training for square gates, which there no longer is, and train_circuit.py saved before
# they named it. Each grew only at its end, so an older one has the first of these.
_RACE = (
    *("minutes", "drones", "seed", "speed_limit_mps", "carry_on", "conditions"),
    *("by_camera", "entropy", "room"),
)
_PIPES = (
    *("circuits", "budget", "drones", "seed", "carry_on", "conditions"),
    *("last_crash", "entropy", "by_camera", "discount", "made_up"),
)
# What every training of a pilot did until it could be told otherwise, and so what one did that
# does not say. These are what was, and do not follow what a training does today if not told.
BEFORE: dict[str, Any] = {
    "standing": 0.1,
    "start_off": [0.0, 0.0],
    "waits_s": 0.0,
    "last_spread": 1.0,
    "conditions.camera_deg": 32.0,
    "conditions.camera_off_deg": 0.5,
    "conditions.measured_to": None,
    "conditions.joint_off_m": 0.01,
    "conditions.weak_motor": 0.0,
    "conditions.freezes": 0.0,
    "pace": None,
    "close": 0.0,
    "missed": 0.0,
    "guarded": False,
}
# Saved by every training, but nothing among pipes goes by them.
IDLE = ("conditions.gate_off_m", "conditions.gate_turned_deg")
_UNKNOWN = object()


def read(text: str) -> Any:
    """What repr() wrote, as plain lists, numbers and words. A dataclass becomes a dict of its
    fields, with the name of its class under "is". Raises ValueError for any other text."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError(f"not what repr() writes: {text[:80]}") from error
    return _plain(tree.body)


def _plain(node: ast.expr) -> Any:
    match node:
        case ast.Constant(value=value):
            return value
        case ast.Tuple(elts=items) | ast.List(elts=items):
            return [_plain(item) for item in items]
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_plain(operand)
        case ast.Name(id="inf"):
            return math.inf
        case ast.Name(id="nan"):
            return math.nan
        case ast.Call(func=ast.Name(id=name), args=[only], keywords=[]) if name in _PATHS:
            return _plain(only)
        case ast.Call(func=ast.Name(id=name), args=[], keywords=fields):
            return {"is": name} | {field.arg: _plain(field.value) for field in fields}
    raise ValueError(f"not what repr() writes of settings: {ast.unparse(node)[:80]}")


def flat(settings: Any) -> dict[str, Any]:
    """Each setting by its name, with a dot before a setting inside another, as in
    conditions.video_frames. In a list that was saved without names each has its name by its
    place, and what is known by none is listed under UNNAMED."""
    if isinstance(settings, dict):
        return _fields(settings, "")
    if not isinstance(settings, list):
        return {UNNAMED: [settings]}
    order = _order(settings)
    found, rest = dict(zip(order, settings, strict=False)), settings[len(order) :]
    if order == _DETECTOR:
        return found | {"real": rest}
    budget = found.pop("budget", {})
    return _fields(found | budget, "") | ({UNNAMED: rest} if rest else {})


def _order(saved: list[Any]) -> tuple[str, ...]:
    """The names of what a list holds that was saved without them, told by what it starts with.
    None at all if no training that is known here saved it."""
    match saved:
        case [float(), *rest]:  # the minutes: of a race if its drones flew in some conditions
            raced = any(isinstance(item, dict) and item.get("is") == "Conditions" for item in rest)
            return _RACE if raced else _DETECTOR
        case [list(), {"is": "Budget"}, *_]:
            return _PIPES
    return ()


def _fields(told: dict[str, Any], before: str) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in told.items():
        if name == "is" or before + name in IDLE or value == math.inf:  # no limit, say nothing
            continue
        if isinstance(value, dict):
            found |= _fields(value, f"{before}{name}.")
        else:
            found[before + name] = value
    return found


def _frames(span: list[int]) -> str:
    low, high = (round(frames * FRAME_MS) for frames in span)
    if high == 0:
        return "not at all"
    return f"{low} ms" if low == high else f"{low} to {high} ms"


def _points(points: float) -> str:
    return f"{points:g} point" + ("" if points == 1 else "s")


def track(name: str) -> str:
    """What a track is called where there is little room."""
    if name in names():
        return short(name)
    return "New made-up tracks" if name == UNSEEN else name


def _rows(chosen: Iterable[str]) -> str:
    """S6 Track 1 and S6 Track 2, or S6 Tracks 1 to 5."""
    seasons: dict[int | None, list[str]] = {}
    for name in dict.fromkeys(chosen):
        season = about(name)["season"] if name in names() else None
        seasons.setdefault(season, []).append(name)
    said = []
    for season, some in seasons.items():
        numbers = sorted(about(name)["number"] for name in some) if season else []
        if len(numbers) > 2 and numbers[-1] - numbers[0] == len(numbers) - 1:
            said.append(f"S{season} Tracks {numbers[0]} to {numbers[-1]}")
        else:
            said += map(track, some)
    return listed(said)


def _tracks(chosen: list[str]) -> str:
    """Those that a training was on. One that is flown more often than the others is named again
    behind them, as it was chosen."""
    more = [name for place, name in enumerate(chosen) if name in chosen[:place]]
    return _rows(chosen) + (f", and {_rows(more)} more often" if more else "")


FEW = 2  # seasons that are named one by one where there is little room


def learned(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The tracks that a training was on, for a list: in a few words, and of which seasons they
    are, by which the page sifts, where our own have "own" and made-up ones "made-up"."""
    asked: list[str] = settings.get("circuits") or []
    some = [name for name in dict.fromkeys(asked) if name in names()]
    seasons = sorted({about(name)["season"] or 0 for name in some}, reverse=True)
    raced = [season for season in seasons if season]
    says = _tracks(some) if some else ""
    if len(raced) > FEW:
        says = f"{len(some)} tracks, S{raced[-1]} to S{raced[0]}"
    kinds = [str(season) if season else OWN for season in seasons]
    if settings.get("made_up"):
        says = f"{says}, made-up ones" if says else "Made-up tracks"
        kinds.append("made-up")
    return {"says": says, "kinds": kinds}


def _yes(value: bool) -> str:
    return "yes" if value else "no"


# What each setting is called on the screen, and how its value is said. In the order shown.
SAID: dict[str, tuple[str, Callable[[Any], str]]] = {
    "carry_on": (
        "Goes on from",
        lambda v: PurePath(v).stem if v else "nothing: it starts from scratch",
    ),
    "circuits": ("Tracks", _tracks),
    "made_up": ("Made-up tracks as well", lambda v: f"{v:,}" if v else "none"),
    "hard": ("Made-up tracks as hard as real ones", _yes),
    "updates": ("Updates to do", lambda v: f"{v:,}"),
    "minutes": ("Minutes to train", lambda v: f"{v:g}"),
    "drones": ("Drones flying at once", lambda v: f"{v:,}"),
    "standing": ("Flights that start from the floor", percent),
    "start_off": (
        "Those stand off their spot by up to",
        lambda v: f"{100 * v[0]:g} cm and {v[1]:g}°" if any(v) else "nothing",
    ),
    "waits_s": ("Those are kept there first for up to", lambda v: f"{v:g} s"),
    "batch": ("Pictures in a batch", lambda v: f"{v:,}"),
    "pictures": ("Pictures it is shown", str),
    "real": (
        "Real pictures as well",
        lambda v: listed([PurePath(file).name for file in v]) if v else "none",
    ),
    "by_camera": (
        "Where it is",
        lambda v: "worked out from what its camera sees" if v else "it is told, nearly right",
    ),
    "look_ahead": ("Told where it will be when its sticks act", _yes),
    "know_itself": ("Told what the filter works out about its own drone", _yes),
    "remember": (
        "Its own last sticks that it is told",
        lambda v: f"{v}" if v else "as many as before",
    ),
    "tune": ("Flight controller settings", lambda v: PurePath(v).name),
    "conditions.video_frames": ("Video arrives late by", _frames),
    "conditions.video_jitter": ("and a frame later still", lambda v: f"{percent(v)} of the time"),
    "conditions.stick_frames": ("Sticks act late by", _frames),
    "conditions.camera_deg": ("Camera looks up by", lambda v: f"{v:g}°"),
    "conditions.camera_off_deg": ("and that is known to", lambda v: f"{v:g}°"),
    "conditions.measured_to": (
        "Its own delay is known to",
        lambda v: "not measured" if v is None else f"{v * FRAME_MS:g} ms",
    ),
    "conditions.joint_off_m": ("Pipe joints are off the plan by", lambda v: f"{100 * v:g} cm"),
    "conditions.weak_motor": (
        "One motor is weaker by",
        lambda v: f"up to {percent(v)}" if v else "nothing",
    ),
    "conditions.freezes": (
        "Video freezes",
        lambda v: f"{v:g} times a second" if v else "never",
    ),
    "pace": (
        "Flying faster costs from",
        lambda v: "no speed: it may be as fast as it likes" if v is None else f"{v:g} m/s",
    ),
    "close": (
        "A metre flown right beside a pipe costs",
        lambda v: _points(-v) if v else "nothing",
    ),
    "last_crash": ("A crash costs", lambda v: _points(-v)),
    "missed": ("Flying past a gate costs", lambda v: _points(-v) if v else "nothing"),
    "guarded": (
        "Getting lost",
        lambda v: "ends the flight, and costs as much" if v else "doesn't end a flight",
    ),
    "unsure": (
        "A metre of doubt where it is costs",
        lambda v: f"{_points(-v)} a second" if v else "nothing",
    ),
    "entropy": ("Reward for trying things out", lambda v: f"{v:g}"),
    "last_spread": (
        "Most chance in its sticks by the end",
        lambda v: f"{v:g}" if v < LAST_SPREAD else "as much as it likes",
    ),
    "discount": ("A reward one frame later counts", lambda v: f"{v:g} as much"),
    "seed": ("Seed for its chances", str),
}
# In SAID the name of each of these leans on the setting above it. This is what it is called
# where that one may not stand above it.
ALONE = {
    "conditions.video_jitter": "Video is a frame later still",
    "conditions.camera_off_deg": "Camera angle is known to",
}


def _known(key: str) -> tuple[str, Callable[[Any], str]]:
    """What a setting is called, and how its value is said. One that is not known here keeps its
    own name and is shown as it was saved."""
    if key == UNNAMED:
        return "Saved without names", lambda v: ", ".join(map(str, v))
    return SAID.get(key, (key.replace("_", " ").replace(".", ": ").capitalize(), str))


def said(key: str, value: Any) -> tuple[str, str]:
    """What a setting is called, and its value in words. One that is not known here keeps its own
    name and is shown as it was saved."""
    name, words = _known(key)
    try:
        return name, words(value)
    except (TypeError, ValueError, AttributeError, KeyError):  # saved as something unexpected
        return name, str(value)


def named(key: str) -> str:
    """What a setting is called where it may stand without the one above it in SAID, as among
    the few that two trainings differ in."""
    return ALONE.get(key) or _known(key)[0]


# A setting in a few words, for where several trainings are told apart by one of them.
BRIEF: dict[str, Callable[[Any], str]] = {
    "carry_on": lambda v: f"goes on from {PurePath(v).stem}" if v else "starts from scratch",
    "circuits": _tracks,
    "made_up": lambda v: f"{v:,} made-up tracks" if v else "no made-up tracks",
    "hard": lambda v: "hard made-up tracks" if v else "easy made-up tracks",
    "updates": lambda v: f"{v:,} updates",
    "minutes": lambda v: f"{v:g} minutes",
    "drones": lambda v: f"{v:,} drones",
    "standing": lambda v: f"{percent(v)} start from the floor",
    "start_off": lambda v: (
        f"starts up to {100 * v[0]:g} cm and {v[1]:g}° off" if any(v) else "starts on the spot"
    ),
    "waits_s": lambda v: f"waits up to {v:g} s on the floor" if v else "takes off at once",
    "by_camera": lambda v: "flies by its camera" if v else "is told where it is",
    "look_ahead": lambda v: "looks ahead" if v else "does not look ahead",
    "know_itself": lambda v: "knows its own drone" if v else "does not know its own drone",
    "tune": lambda v: f"{PurePath(v).name} settings",
    "conditions.video_frames": lambda v: f"video {_frames(v)} late" if max(v) else "video on time",
    "conditions.stick_frames": lambda v: (
        f"sticks {_frames(v)} late" if max(v) else "sticks on time"
    ),
    "conditions.video_jitter": lambda v: (
        f"video a frame later still {percent(v)} of the time" if v else "video never later still"
    ),
    "conditions.camera_deg": lambda v: f"camera looks up by {v:g}°",
    "conditions.camera_off_deg": lambda v: (
        f"camera angle known to {v:g}°" if v else "camera angle known exactly"
    ),
    "conditions.measured_to": lambda v: (
        "its delay not measured" if v is None else f"its delay known to {v * FRAME_MS:g} ms"
    ),
    "conditions.joint_off_m": lambda v: f"joints {100 * v:g} cm off the plan",
    "conditions.weak_motor": lambda v: (
        f"one motor up to {percent(v)} weaker" if v else "motors equally strong"
    ),
    "conditions.freezes": lambda v: (
        f"video freezes {v:g} times a second" if v else "video never freezes"
    ),
    "pace": lambda v: "no speed limit" if v is None else f"pace {v:g} m/s",
    "close": lambda v: f"flying close costs {_points(-v)}" if v else "flying close costs nothing",
    "last_crash": lambda v: f"a crash costs {_points(-v)}",
    "missed": lambda v: (
        f"a missed gate costs {_points(-v)}" if v else "a missed gate costs nothing"
    ),
    "guarded": lambda v: "getting lost ends a flight" if v else "getting lost ends no flight",
    "unsure": lambda v: f"doubt costs {_points(-v)}" if v else "doubt costs nothing",
    "entropy": lambda v: f"{v:g} for trying things out",
    "last_spread": lambda v: f"chance falls to {v:g}" if v < LAST_SPREAD else "chance as it likes",
    "discount": lambda v: f"later rewards count {v:g}",
    "seed": lambda v: f"seed {v}",
}


def brief(key: str, value: Any) -> str:
    """A setting in a few words, such as "doubt costs 3 points"."""
    try:
        return BRIEF[key](value)
    except (KeyError, TypeError, ValueError, AttributeError):
        name, words = said(key, value)
        return f"{name.lower()}: {words}"


def ordered(keys: Iterable[str]) -> list[str]:
    """Settings in the order they are shown: that of SAID, then the ones that are not known here,
    and last what was saved without names."""
    places = {key: place for place, key in enumerate(SAID)}
    return sorted(keys, key=lambda key: (key == UNNAMED, places.get(key, len(places)), key))


def told(settings: dict[str, Any]) -> list[dict[str, str]]:
    """Every setting as a row for the screen: its key, its name and its value in words."""
    rows = []
    for key in ordered(settings):
        name, value = said(key, settings[key])
        rows.append({"key": key, "name": name, "value": value})
    return rows


def had(settings: dict[str, Any], key: str, unknown: Any = None) -> Any:
    """A setting as a training had it: as it saved it, or else as every training did before one
    could be told otherwise. `unknown` if neither says."""
    return settings.get(key, BEFORE.get(key, unknown))


def words(settings: dict[str, Any], key: str) -> str | None:
    """The value of a setting in words, as a training had it. None if it had none that is
    known."""
    value = had(settings, key, _UNKNOWN)
    return None if value is _UNKNOWN else said(key, value)[1]


def briefly(settings: dict[str, Any], keys: list[str]) -> list[str]:
    """Some settings of a training in a few words each, as it had them. One that it is not
    known to have had is left out."""
    values = ((key, had(settings, key, _UNKNOWN)) for key in keys)
    return [brief(key, value) for key, value in values if value is not _UNKNOWN]


def same(one: Any, other: Any) -> bool:
    """Whether two settings are the same. A file that a cluster was given for a training is there
    in a folder called after what is in it: it is the same as the one here by its name."""
    if isinstance(one, str) and isinstance(other, str):
        a, b = PurePath(one), PurePath(other)
        if (a.parts[:1] == (GIVEN,)) != (b.parts[:1] == (GIVEN,)):
            return a.name == b.name
    return one == other


def differing(one: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """The settings that two trainings do not share, in the order they are shown. Where it is known
    what an older training did without being told, that counts as what it was told. Any other
    setting that only one of them has counts only if it is switched on there: the older
    training was not asked."""

    def differs(key: str) -> bool:
        a, b = had(one, key, _UNKNOWN), had(other, key, _UNKNOWN)
        if a is _UNKNOWN or b is _UNKNOWN:
            return bool(b if a is _UNKNOWN else a)
        return not same(a, b)

    return ordered(key for key in {*one, *other} if differs(key))
