"""A stand-in for the program that flies a pilot again, for the tests of the dashboard.

It is asked as `air65 fly-again` is, after the folder it keeps its notes in, and does in a moment
what the file to_do there says: "fly" makes the flight, "crash" ends with an error, and "wait"
flies once a file called go is there. Each flight it is started for is added to the file asked.
"""

import json
import os
import sys
import time
from pathlib import Path

TRACK = "RaceGOW 6, Track 1"  # the title of the track its replays are flown on
PLACES = {
    "drones": 400,
    "laps": 10,
    "finished": 344,
    "crashed": 53,
    "gave_up": 3,
    "gates": [4, 14, 3, 1, 1, 3, 10, 7, 0, 3, 6, 1],
    "endings": [],
    "took_s": 285.0,
}


def main() -> None:
    notes, kind, pilot, circuit, out = sys.argv[1:]
    with (Path(notes) / "asked").open("a", encoding="utf-8") as asked:
        asked.write(f"{kind} {Path(pilot).stem} {circuit}\n")
    to_do = (Path(notes) / "to_do").read_text(encoding="utf-8")
    print("0.250", flush=True)
    while to_do == "wait" and not (Path(notes) / "go").exists():
        time.sleep(0.01)
    if to_do == "crash":
        print("the pilot would not fly", flush=True)
        sys.exit(1)
    if kind == "replay":
        made = {"title": TRACK, "teams": [{"name": Path(pilot).stem, "poses": ""}]}
    else:
        made = PLACES | {"circuit": circuit, "card": os.environ["CUDA_VISIBLE_DEVICES"]}
    Path(out).write_text(json.dumps(made, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
