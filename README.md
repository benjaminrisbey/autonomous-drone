# autonomous-drone

A small racing drone, a BETAFPV Air65, that flies itself round a track. A computer watches the
drone's video, works out where it is and sends stick commands back. The idea follows Saqoosha's
[tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw).

The simulator comes first. A policy learns to fly in it, on thousands of drones at once, before
anything runs on the real drone.

| Stage | What | Status |
| --- | --- | --- |
| 1 | One simulated drone, checked against the C++ simulator in `drone-project` | done |
| 2 | Thousands at once on the GPU, with the speed measured | done |
| 3 | Track: gates, passes, crashes, a viewer | viewer done, the rest next |
| 4 | First trained policy | |
| 5 | Delays, and a different drone every time | |
| 6 | Simulated camera and the gate detector | |
| 7 | Position from the detected gates | |
| 8 | Ten laps from pictures alone | |

## Set up

Linux or WSL, with [uv](https://docs.astral.sh/uv/) and g++:

```bash
uv sync
uv run pytest -n 12
```

Watch it fly at <http://localhost:8765>, steered by a script that knows its exact position:

```bash
uv run python -m air65.viewer
```

The comparison with C++ needs a `drone-project` checkout in `~/drone-project`, or wherever
`DRONE_PROJECT` says. It only reads it. Without one, those tests are skipped.

## What's here

| Path | What |
| --- | --- |
| `src/air65/sim.py` | Motors, battery and body, for any number of drones |
| `src/air65/fast.py` | The same simulator, about 50 times quicker for many drones |
| `src/air65/speed.py` | Measures that |
| `src/air65/controller.py` | The flight controller's acro mode: sticks to motor commands |
| `src/air65/params.py` | The drones' numbers, and where each came from |
| `src/air65/course.py` | The four-gate oval |
| `src/air65/pilot.py` | The scripted pilot |
| `src/air65/viewer.py`, `viewer.html` | The live 3D view, and recordings of it |
| `reference/` | A small program that flies `drone-project`'s own C++ quad and controller |

```python
import torch
from air65.params import AIR65
from air65.sim import Sim

sim = Sim(AIR65, n=1000, device="cuda")
sticks = torch.tensor([0.0, 0.0, 0.0, 0.5], device="cuda").repeat(1000, 1)
sim.step(sticks)  # 10 ms of flight: roll, pitch, yaw, throttle
```

For training, use `FastSim` from `air65.fast` the same way.

World axes are North-East-Down, so height is `-position[:, 2]`.

## How fast it is

On an RTX 4090, from `uv run python -m air65.speed`, with the physics at 1000 steps a second:

| Drones | Frames a second, each | All together | GPU memory |
| ---: | ---: | ---: | ---: |
| 1,024 | 3,061 | 3.1 million | 0.1 GB |
| 4,096 | 2,895 | 11.9 million | 0.1 GB |
| 16,384 | 2,448 | 40.1 million | under 0.1 GB |
| 65,536 | 1,424 | 93.3 million | 0.1 GB |
| 262,144 | 338 | 88.6 million | 0.4 GB |
| 1,048,576 | 61 | 63.5 million | 1.5 GB |

A frame is 10 ms of flight. So 65,536 drones is the best number, and together they fly almost 11
days every second. That is the physics and flight controller alone: training will be slower, as it
adds the gates, the policy and its learning.

## How close it is

- **To the C++ simulator:** within 3 mm and 0.05° over three-second flights of up to 35 m,
  including full sticks at over 700°/s. That is at the C++ simulator's 8000 steps a second.
- **At 1000 steps a second**, the default here for speed: within 3 cm and 0.9° on the one flight
  compared, which has no full sticks in it.
- **To a real Air65:** not known yet. It hovers at 32 % throttle, and a 300 mAh battery lasts 4.3
  minutes at 55 %, both in line with
  [Oscar Liang's review](https://oscarliang.com/betafpv-air65/). The throttle curve was fitted to
  the hover figure. Inertia, drag, motor lag and battery resistance are guesses until there is a
  drone to measure.

Not modelled: the drone's angle mode, arming and failsafe, gyro noise, air moving near walls and the
floor, and bouncing. Touching the ground in flight counts as a crash.

## Licence

[MIT](LICENSE). The physics and controller are ported from `drone-project`, also MIT.
