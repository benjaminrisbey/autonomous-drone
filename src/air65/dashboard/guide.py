"""What the Guide screen explains: the pilot's network, what one update does, what earns points
and how a training goes from start to end.

The numbers are taken from the code that trains, so that the page cannot drift away from it.
"""

from math import prod
from typing import Any

from air65.physics.sim import STICK_HZ
from air65.pilots.circuit_link import CIRCUIT_LOOK, GATES_TOLD, GUIDE_TOLD_M, PIPES_TOLD
from air65.pilots.policy import ITSELF, MOTION
from air65.training import ppo, train_circuit

from .runs import LEVEL_LINES, QUIET_S, STATES, Run
from .shown import inner, measure
from .words import MINUS, percent

STICKS = ("Roll", "Pitch", "Yaw", "Throttle")
Shapes = dict[str, tuple[int, ...]]  # the size of each table of numbers in a saved pilot


def layers(shapes: Shapes, part: str) -> list[int]:
    """How many numbers go into each layer of a part of a saved pilot, and how many come out of
    the last."""
    tables = [shape for name, shape in shapes.items() if name.startswith(part) and len(shape) == 2]
    return [tables[0][1], *(shape[0] for shape in tables)] if tables else []


def numbers(shapes: Shapes, part: str) -> int:
    """How many numbers a part of a saved pilot is made of."""
    return sum(prod(shape) for name, shape in shapes.items() if name.startswith(part))


def told(inputs: int) -> list[dict[str, Any]]:
    """What a pilot that races round pipes is told, in the order of its inputs."""
    itself = _itself(inputs)
    sticks = inputs - CIRCUIT_LOOK - itself
    rows = (
        ("How it is moving", MOTION),
        ("Its own last sticks", sticks),
        (f"The next {GATES_TOLD} gates", 12 * GATES_TOLD),
        (f"The {PIPES_TOLD} nearest pipes", 3 * PIPES_TOLD),
        ("The line ahead", 3 * len(GUIDE_TOLD_M)),
        ("Its own drone", itself),
    )
    return [{"name": name, "count": count} for name, count in rows if count]


def _itself(inputs: int) -> int:
    """How many of a pilot's inputs are about its own drone: ITSELF or none. What the others leave
    over is its last sticks, and those come in fours."""
    return ITSELF if (inputs - CIRCUIT_LOOK) % 4 == ITSELF % 4 else 0


def network(shapes: Shapes | None) -> dict[str, Any] | None:
    """The network of a saved pilot that races round pipes. None if the file is not one."""
    shapes = shapes or {}
    act = layers(shapes, "act.")
    if len(act) < 2 or act[0] < CIRCUIT_LOOK or (act[0] - CIRCUIT_LOOK - _itself(act[0])) % 4:
        return None
    learnt, judge = numbers(shapes, "act."), layers(shapes, "judge.")
    return {
        "layers": act,
        "numbers": learnt,
        "inputs": told(act[0]),
        "outputs": list(STICKS),
        "judge": {"layers": judge, "numbers": numbers(shapes, "judge.")},
        "says": f"{learnt:,} learnt numbers move the sticks {STICK_HZ:g} times a second.",
    }


def update(run: Run | None) -> list[dict[str, str]]:
    """What one update does, in four steps."""
    drones = (run.settings.get("drones") if run else None) or train_circuit.Lesson(()).drones
    flown = ppo.FRAMES / STICK_HZ
    rows = (
        ("Fly", f"{drones:,} drones fly for {flown:g} s"),
        ("Score", "Every moment gets its points"),
        ("Judge", "Which sticks did better than expected?"),
        ("Nudge", f"The pilot moves {ppo.PASSES * ppo.BATCHES} small steps towards those"),
    )
    return [{"name": name, "does": does} for name, does in rows]


def earns(run: Run | None) -> list[dict[str, str]]:
    """What earns a drone points and what costs it points, at this training's prices."""
    settings = run.settings if run else {}
    crash, grows = ppo.Crashes(), ""
    if not settings.get("carry_on"):
        start, end = crash.grows
        when = f"from {percent(start)} to {percent(end)} of the training"
        grows = f"{-crash.first:g} at first, and more {when}"
    pace = settings.get("pace")
    rows = [
        ("+1", "for every metre along the line", "" if pace is None else f"Up to {pace:g} m/s"),
        (f"+{train_circuit.GATE:g}", "for every gate", ""),
        (
            f"{MINUS}{-settings.get('last_crash', train_circuit.LAST_CRASH):g}",
            "for a crash",
            grows,
        ),
        ("a little", "off for spinning and jerky sticks", ""),
    ]
    if pace is not None:
        too_fast = f"{MINUS}{-train_circuit.TOO_FAST:g}"
        # Right after what its speed earns.
        rows.insert(1, (too_fast, f"a second for each m/s above {pace:g}", ""))
    if settings.get("missed"):
        late = f"Or none within {train_circuit.MISSED_S:g} s"
        rows.append((f"{MINUS}{-settings['missed']:g}", "for a missed gate", late))
    if settings.get("close"):
        close = f"Less with more air, nothing from {100 * train_circuit.ENOUGH_AIR_M:g} cm on"
        rows.append(
            (f"{MINUS}{-settings['close']:g}", "for every metre right beside a pipe", close)
        )
    if settings.get("unsure"):
        doubt = f"About where it is, for up to {train_circuit.MOST_DOUBT_M:g} m of it"
        rows.append((f"{MINUS}{-settings['unsure']:g}", "a second for each metre of doubt", doubt))
    return [{"points": points, "what": what, "says": says} for points, what, says in rows]


def stages(run: Run | None) -> list[dict[str, str]]:
    """How a training goes from start to end."""
    settings = run.settings if run else {}
    updates = settings.get("updates")
    much = f"{updates:,} updates" if updates else "All its updates"
    start = "a pilot that can already fly" if settings.get("carry_on") else "nothing"
    rows = (
        ("Starting", "n", "Builds its simulator, for a minute or two."),
        ("Learning", "y", f"{much}, from {start}."),
        ("Settling", "y", f"From {percent(ppo.FADES_FROM)} on its steps shrink to nothing."),
        ("Testing", "b", "1,000 new drones fly ten laps on each track."),
        ("Finished", "g", "The pilot can be raced, replayed or trained on."),
    )
    return [{"name": name, "look": look, "says": says} for name, look, says in rows]


def otherwise() -> list[dict[str, str]]:
    """The states of a training that does not go from start to end, each with what to do."""
    minutes = LEVEL_LINES * ppo.SHOW_EVERY_S / 60
    rows = (
        ("levelling off", f"No better than {minutes:g} minutes ago. Early on, it is stuck."),
        ("stalled", f"Nothing printed for {QUIET_S:g} s."),
        ("failed", "Ended with an error, which Now shows."),
        ("stopped", "Ended early, with no error. Start it again with --resume to go on."),
        ("waiting", "In the queue of another machine."),
        ("out of touch", "No word from its machine. See whether `air65 cluster fetch` runs."),
    )
    return [{"name": STATES[key][0], "look": STATES[key][1], "says": says} for key, says in rows]


WORDS = (
    ("Update", "One round of fly, score, judge and nudge."),
    ("Reward", "The points a drone earns in a second."),
    ("Trying things out", "The chance added to the sticks, to find better ways."),
    ("Step size", "How far one nudge may move the pilot."),
    ("Flew clean", "All ten laps without touching anything."),
    ("Best three laps", "The quickest three in a row of ten. A pilot's is its middle drone's."),
    ("By its camera", "It works out where it is from the joints it sees."),
)


def words(run: Run | None) -> list[dict[str, str]]:
    """The words the screens use. Those for the numbers of a journal are among them only for a
    run that keeps one: no other run's screens have them."""
    noted = [measure(key, "") for key in inner(run)] if run else []
    rows = (*WORDS, *((told.name, told.says) for told in noted if told.says))
    return [{"word": word, "says": says} for word, says in rows]


def guide(run: Run | None, shapes: Shapes | None) -> dict[str, Any]:
    """Everything the Guide screen shows, about this run if there is one."""
    return {
        "name": run.name if run else None,
        "network": network(shapes),
        "update": update(run),
        "earns": earns(run),
        "stages": stages(run),
        "otherwise": otherwise(),
        "words": words(run),
    }
