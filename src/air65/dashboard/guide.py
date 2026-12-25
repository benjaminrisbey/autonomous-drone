"""What the Guide screen explains: the pilot's network, what one update does, what earns points
and how a training goes from start to end.

The numbers are taken from the code that trains, so that the page cannot drift away from it.
"""

from math import prod
from typing import Any

from air65.physics.sim import STICK_HZ
from air65.pilots.circuit_link import CIRCUIT_LOOK, GATES_TOLD, GUIDE_TOLD_M, PIPES_TOLD
from air65.pilots.policy import ITSELF, MOTION
from air65.tracks.circuit_race import LAPS_TIMED
from air65.training import ppo, train_circuit

from .runs import LEVEL_LINES, QUIET_S, STATES, Run
from .shown import inner, measure
from .words import MINUS, big, percent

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
    sticks, points = inputs - CIRCUIT_LOOK - itself, len(GUIDE_TOLD_M)
    near, far = GUIDE_TOLD_M[0], GUIDE_TOLD_M[-1]
    rows = (
        (
            "How it is moving",
            MOTION,
            "Its speed, which way is up, how fast it turns, its height and its battery.",
        ),
        (
            "Its own last sticks",
            sticks,
            (
                f"The last {sticks // 4} it sent. With a delay they are still on their way when it "
                "decides."
            ),
        ),
        (
            f"The next {GATES_TOLD} gates",
            12 * GATES_TOLD,
            "Where each one is, seen from the drone, and how it is turned.",
        ),
        (f"The {PIPES_TOLD} nearest pipes", 3 * PIPES_TOLD, "So that it can keep clear of them."),
        (
            "The line ahead",
            3 * points,
            f"{points} points of the line through the gates, {near:g} to {far:g} m ahead.",
        ),
        (
            "Its own drone",
            itself,
            (
                "What it has worked out in flight: how strong this drone is, how late it obeys, "
                "how much the air slows it, and how sure it is of where it is."
            ),
        ),
    )
    return [{"name": name, "count": count, "says": says} for name, count, says in rows if count]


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
    judged = "A second network, the judge, is used only in training."
    if judge and judge[0] > act[0]:
        judged += (
            f" It is shown {judge[0] - act[0]} numbers more than the pilot: where everything "
            "truly is at that moment, which the pilot cannot know in flight."
        )
    return {
        "layers": act,
        "numbers": learnt,
        "inputs": told(act[0]),
        "outputs": list(STICKS),
        "judge": {"layers": judge, "numbers": numbers(shapes, "judge."), "says": judged},
        "says": (
            f"{act[0]} numbers go in, {STICK_HZ:g} times a second, and four sticks come out. In "
            f"between are {len(act) - 2} layers of sums. All that the pilot has learnt is the "
            f"{learnt:,} numbers those sums use."
        ),
    }


def update(run: Run | None) -> list[dict[str, str]]:
    """What one update does, in four steps."""
    drones = (run.settings.get("drones") if run else None) or train_circuit.Lesson(()).drones
    frames, flown = ppo.FRAMES * drones, ppo.FRAMES / STICK_HZ
    rows = (
        (
            "Fly",
            f"{drones:,} drones fly for {flown:g} s",
            (
                "Each adds a little chance to its sticks, to try things out. That gives "
                f"{big(frames)} frames to learn from."
            ),
        ),
        (
            "Score",
            "Every frame gets its points",
            (
                "Metres along the line and gates earn points. A crash, spinning and jerky sticks "
                "cost points."
            ),
        ),
        (
            "Judge",
            "Which sticks did better than expected?",
            (
                "A second network, the judge, guesses the points to come from each moment. Sticks "
                "that earned more than its guess were good ones."
            ),
        ),
        (
            "Nudge",
            f"The pilot moves {ppo.PASSES * ppo.BATCHES} small steps",
            (
                "Towards the sticks that did better, and never far from what it did before, so "
                "that one bad batch cannot undo what it knows."
            ),
        ),
    )
    return [{"name": name, "does": does, "says": says} for name, does, says in rows]


def earns(run: Run | None) -> list[dict[str, str]]:
    """What earns a drone points and what costs it points, at this training's prices."""
    settings = run.settings if run else {}
    crash, grows = ppo.Crashes(), ""
    if not settings.get("carry_on"):
        start, end = crash.grows
        grows = (
            f" From scratch it starts at {-crash.first:g} and grows between {percent(start)} and "
            f"{percent(end)} of the training: a pilot that fears a crash from the start never "
            "dares to move."
        )
    pace = settings.get("pace")
    limit = ". There is no speed limit." if pace is None else f", up to {pace:g} m/s."
    rows = [
        ("+1", "for every metre along the line", f"So whoever is quicker earns more{limit}"),
        (f"+{train_circuit.GATE:g}", "for every gate", "For flying through it, not round it."),
        (
            f"{MINUS}{-settings.get('last_crash', train_circuit.LAST_CRASH):g}",
            "for a crash",
            "The flight ends there." + grows,
        ),
        (
            "a little",
            "off for spinning and jerky sticks",
            "Enough against needless spinning and twitching, too little to stop a fast turn.",
        ),
    ]
    if pace is not None:
        too_fast = (
            f"{MINUS}{-train_circuit.TOO_FAST:g}",
            f"a second for each m/s above {pace:g}",
            "That is more than the speed earns, so it learns to keep to that pace.",
        )
        rows.insert(1, too_fast)  # right after what its speed earns
    if settings.get("missed"):
        missed = (
            f"{MINUS}{-settings['missed']:g}",
            "for a missed gate",
            f"If the next one takes over {train_circuit.MISSED_S:g} s, the flight ends there.",
        )
        rows.append(missed)
    if settings.get("close"):
        close = (
            f"{MINUS}{-settings['close']:g}",
            "for every metre right beside a pipe",
            (
                "Less of it the more air there is, and nothing from "
                f"{100 * train_circuit.ENOUGH_AIR_M:g} cm on. It teaches the pilot not to cut "
                "corners too finely."
            ),
        )
        rows.append(close)
    if settings.get("unsure"):
        doubt = (
            f"{MINUS}{-settings['unsure']:g}",
            "a second for each metre of doubt",
            (
                f"About where it is, for up to {train_circuit.MOST_DOUBT_M:g} m of it. It teaches "
                "the pilot to fly so that its camera keeps seeing joints."
            ),
        )
        rows.append(doubt)
    return [{"points": points, "what": what, "says": says} for points, what, says in rows]


def stages(run: Run | None) -> list[dict[str, str]]:
    """How a training goes from start to end."""
    settings = run.settings if run else {}
    updates = settings.get("updates")
    much = f"{updates:,} updates" if updates else "its updates"
    if settings.get("carry_on"):
        start = "It goes on from a pilot that can already fly."
    else:
        start = "It starts from a pilot that knows nothing: for the first minutes its drones fall."
    rows = (
        (
            "Starting",
            "n",
            (
                "It builds its simulator: the drones, the tracks and their delays. A minute or two "
                "go by without numbers."
            ),
        ),
        ("Learning", "y", f"It does {much}. {start}"),
        (
            "Settling",
            "y",
            (
                f"From {percent(ppo.FADES_FROM)} on, its steps and its trying out shrink, to "
                "nothing at the end. The pilot stops exploring and polishes what it has."
            ),
        ),
        (
            "Testing",
            "b",
            (
                "Its pilot flies 1,000 drones it never trained with, ten laps on each track. "
                "What counts is how many get round cleanly, and how long the middle one of those "
                f"takes for its best {LAPS_TIMED} laps in a row."
            ),
        ),
        (
            "Finished",
            "g",
            (
                "The pilot is in its .pt file. It can be flown in the race window, replayed in the "
                "browser, or trained on."
            ),
        ),
    )
    return [{"name": name, "look": look, "says": says} for name, look, says in rows]


def otherwise() -> list[dict[str, str]]:
    """The states of a training that does not go from start to end, each with what to do."""
    minutes = LEVEL_LINES * ppo.SHOW_EVERY_S / 60
    rows = (
        (
            "levelling off",
            (
                f"It has not beaten its best of {minutes:g} minutes ago. Late in a training that "
                "is the pilot settling. Early, it is stuck: look at its curve."
            ),
        ),
        (
            "stalled",
            (
                f"Its program is there but has printed nothing for {QUIET_S:g} s. Look at the "
                "machine's numbers along the top."
            ),
        ),
        ("failed", "It ended with an error. Now shows the error from its log."),
        (
            "stopped",
            (
                "It ended early, with no error. Started again with --resume, it goes on from where "
                "it saved."
            ),
        ),
        ("waiting", "It is on another machine, in the queue for a graphics card there."),
        (
            "out of touch",
            (
                "It is on another machine, of which nothing has come for a while: see whether "
                "`air65 cluster fetch` still runs here. The training does not need it."
            ),
        ),
    )
    return [{"name": STATES[key][0], "look": STATES[key][1], "says": says} for key, says in rows]


WORDS = (
    ("Update", "One round of fly, score, judge and nudge. A training is a few thousand of them."),
    (
        "Frame",
        f"One step of one drone: {1000 / STICK_HZ:g} ms, the time between two sets of sticks.",
    ),
    ("Reward", "The points a drone earns in a second of flying. Training pushes it up."),
    ("Trying things out", "The chance added to the sticks. Without it no better way is found."),
    ("Step size", "How far one nudge may move the pilot's numbers."),
    ("Flew clean", "A drone that flew all ten laps of its test without touching anything."),
    (
        "Best three laps",
        (
            "Three in a row from a flying start, which is what a track's records are measured in. "
            "Each drone's quickest three of its ten laps count, and a pilot's time is that of the "
            "middle drone. Any other three laps take longer."
        ),
    ),
    ("Goes on from", "A training can start from a finished pilot instead of from nothing."),
    (
        "By its camera",
        "The pilot is not told where it is: it works it out from the joints it sees.",
    ),
    ("Late video and sticks", "The radio takes time. The simulator is as late as the real one."),
    (
        "Replay",
        "A few drones flown again by a finished pilot and drawn, to watch in the browser.",
    ),
    (
        "Where they crash",
        "A finished pilot's test flown again, counting the crashes on the way to each gate.",
    ),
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
