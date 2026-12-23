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
| 3 | Random tracks: gates, passes, crashes, a viewer | done |
| 4 | First trained policy, on tracks it hasn't seen | done |
| 5 | Delays, and a different drone every time | done |
| 6 | Simulated camera and the gate detector | done |
| 7 | Position from the detected gates | done |
| 8 | Ten laps from pictures, told where the gates are | done |
| 9 | Ten laps in a room it knows nothing about, mapping the gates on a slow first lap | done |

## Set up

Linux or WSL, with [uv](https://docs.astral.sh/uv/) and g++:

```bash
uv sync
uv run pytest -n 12
```

The comparison with C++ needs a `drone-project` checkout in `~/drone-project`, or wherever
`DRONE_PROJECT` says. It only reads it. Without one, those tests are skipped.

Watch 4,000 drones at once in a Raylib window, with what they get wrong and where they lose time:

```bash
uv run --group live python -m air65.live                  # on RaceGOW Track 1, built from pipes
uv run --group live python -m air65.live --track gates    # learning, from the first try on
```

The keys 1 to 4 switch between RaceGOW's Track 1 and Track 2, made-up pipe tracks and gates, and 3 or
4 again gives another one. The made-up ones are flown by `policies/any-pipes.pt`, which practised on
1,000 other made-up tracks. More about the window [below](#the-window).

Tracks 1 and 2 are flown by the newest pilot, if a training has left one in `runs/latest/`: `pipes.pt`,
and `pipes.json` with the drone and the delays it learned with, which the window then uses as well.
Otherwise, or if the window can't give it all that, `policies/pipes.pt` flies them. The window says
which pilot it is.

Or watch a dozen of them race by camera, with the first one's video, the map it makes, and every lap:

```bash
uv run --group live python -m air65.solo              # P changes the pilot, T the track
```

Click a drone in the list to follow it. `--room 6.5 5 2.4` sets the room's length, width and height.

## What's here

| Path | What |
| --- | --- |
| `src/air65/sim.py` | Motors, battery and body, for any number of drones |
| `src/air65/fast.py` | The same simulator, about 50 times quicker for many drones |
| `src/air65/speed.py` | Measures that |
| `src/air65/controller.py` | The flight controller's acro mode: sticks to motor commands |
| `src/air65/params.py` | The drones' numbers, and where each came from |
| `src/air65/course.py` | The room, the oval, and random tracks checked to be flyable |
| `src/air65/race.py` | The rules: gate passes, lap times, crashes and restarts |
| `src/air65/pilot.py` | The scripted pilot |
| `src/air65/policy.py` | The learned pilot: what it is told, and the network |
| `src/air65/train.py`, `evaluate.py` | Teaching it, and testing it on unseen tracks |
| `src/air65/real.py` | Delays, wrong gate positions, and drones that differ |
| `src/air65/camera.py` | The lens, and where things appear in the picture |
| `src/air65/render.py` | Draws what the camera sees, in made-up rooms |
| `src/air65/video.py` | What the camera and the analog radio do to it |
| `src/air65/detector.py`, `train_detector.py` | The network that finds gate corners; teaching and testing it |
| `policies/detector.pt` | The trained detector |
| `src/air65/detector_figures.py` | Measures its mistakes, for the stand-in that makes the same ones |
| `src/air65/estimator.py` | The filter that works out position, speed and tilt |
| `src/air65/eyes.py` | Each drone's camera, and a quick stand-in for the detector |
| `src/air65/sight.py` | Flying by camera: from what was found in the pictures to the sticks |
| `src/air65/seeing.py` | Testing that |
| `src/air65/circuit.py`, `circuits.json` | Race tracks built from pipes: where the pipes, gates and joints are |
| `src/air65/random_circuits.py` | Made-up ones |
| `src/air65/circuit_race.py` | Their rules, and what a policy is told on them |
| `src/air65/pipework.py`, `train_joints.py` | What the camera sees of the joints, and teaching the detector to find them |
| `src/air65/joint_sight.py` | Flying round pipes by camera |
| `src/air65/ahead.py` | Where the drone will be when its sticks take effect |
| `src/air65/train_circuit.py` | Teaching a policy to race round pipes, and testing it |
| `src/air65/replay.py`, `replay.html` | A page that replays a race, with slow motion |
| `policies/joints.pt`, `pipes.pt`, `any-pipes.pt` | The joint detector, a policy for the two real tracks, and one for made-up ones |
| `src/air65/mapping.py` | The slow first lap: looking round, and which gate comes next |
| `src/air65/landing.py` | Braking after the last gate, and landing |
| `src/air65/flightlog.py` | Writes and reads flight logs, the same for simulated and real flights |
| `src/air65/recorder.py` | Fills them from a pilot that flies by camera |
| `src/air65/debrief.py`, `flight.html` | What happened in a flight, compared with the simulator or another flight |
| `src/air65/remote.py` | Flies one drone, real or stand-in, and stops it when something is wrong |
| `src/air65/receiver.py`, `radio.py` | Video in from a real drone, and sticks out to it |
| `src/air65/crsf.py`, `betaflight.py` | The radio's language, and how the flight controller takes sticks and switches |
| `src/air65/settings.py` | Reads a real drone's settings, for the simulator and for the two below |
| `src/air65/rates.py` | Prints the settings that give a drone turn rates for flights by computer |
| `src/air65/preflight.py` | Says what keeps the pilot from flying a drone with those settings |
| `src/air65/stand_in.py` | A simulated drone behind the same connections |
| `real.example.toml` | What has to be said about the hardware |
| `src/air65/realtime.py` | Times the work for one drone, from a picture to the sticks |
| `policies/seeing.pt` | The policy that flies on what the filter works out |
| `policies/first.pt` | The first trained policy, which knows no delays |
| `policies/real.pt` | The one trained for real-life conditions |
| `src/air65/viewer.py`, `feed.py` | The flights that window shows, and the drone's video |
| `src/air65/live.py`, `grounds.py` | The Raylib window with many drones, and the tracks it shows |
| `src/air65/tally.py`, `insight.py` | What it counts for each gate and run, and how it draws that |
| `src/air65/pipe_pilots.py` | Which trained pilot flies round pipes, and what it needs |
| `src/air65/film.py` | Its last half minute, for winding back and replays |
| `src/air65/flown.py`, `pair.py` | The Raylib window with a logged flight beside another, and putting them on one clock |
| `src/air65/solo.py` | The Raylib window with a few that fly by camera |
| `src/air65/window.py` | What both windows have in common |
| `src/air65/pages.py` | Web pages that work as one file, for the debrief and the replay |
| `src/air65/crowd.py`, `swarm.py`, `glow.py`, `panels.py` | Flying them for it, drawing them, the glow, and its panels |
| `src/air65/air65.glb`, `air65.npy`, `model/` | The Air65 in full and as they draw it, and the Blender script that makes it |
| `src/air65/history.py` | Copies of a policy as it learns, and how well each flies |
| `policies/learning.pt` | Those copies, for one training |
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

With the gates, crashes and restarts of `race.py` as well, 65,536 drones on random tracks run at
about 940 frames a second, or 62 million together.

## Tracks

Each drone gets its own track of three to six gates, so that a policy can't learn just one. They are
loops round the room, either way round, with gates at different heights and angles. `is_fair` in
`course.py` throws out any that are too tight or pass too near a wall or another gate. The scripted
pilot flies a lap of 200 of them in each of two room sizes, at 1.8 m/s, without a crash.

**The room is a placeholder.** It is 10 m long, 7 m wide and 2.5 m high, which are made-up sizes. They
will change once there is a real room to race in. Then measure it, put the sizes in `Room` in
`course.py`, and run the tests and measurements below again, as the results may change with them.

Not in there yet: figures of eight, gates above each other, and the gates' legs.

## The first policy

`policies/first.pt` learned in five minutes on an RTX 4090, flying 16,384 drones at once. The network
has changed a little since, so this trains one like it, not the same one:

```bash
uv run python -m air65.train --exact --minutes 5 --out runs/mine.pt
uv run python -m air65.evaluate --exact runs/mine.pt
```

From a standstill on the floor, on random tracks it never trained on, it has to fly ten laps
without touching anything:

| 1,000 drones, each on its own track | Finished | Typical lap |
| --- | ---: | ---: |
| The set used while adjusting the training | 999 | 2.53 s |
| A fresh set | 998 | 2.53 s |
| Another fresh set | 996 | 2.52 s |
| A smaller room, 6.5 by 5 m | 999 | 1.76 s |
| Drones up to 15 % lighter or heavier | 995 | 2.52 s |

All these tracks come from the same generator. Training holds it to about 5 m/s.

It has it easy: it is told its exact speed, tilt and height and exactly where the next gates are
from its point of view, with no delay. It is not told where in the room it is. It could not fly a
real drone yet.

Two things mattered in training. A crash has to cost little at first, or it learns to hover. And
flights are cut short at random, or a good policy stops practising take-offs: without that, 819 of
1,000 finished, and most of the rest hit the first gate.

## Real-life conditions

`policies/real.pt` learned in eight minutes with everything below switched on, and is tested the same
way. Each drone draws its own values and keeps them for a flight:

- What it is told is 20 to 50 ms old, and its sticks arrive 10 to 20 ms late.
- Each gate is typically 3 cm and 3° from where it is told, in each direction.
- Weight, thrust, motor lag, drag, inertia and battery differ from drone to drone: thrust by up to
  15 % and drag by up to 40 %, for example. The ranges are at the top of `real.py`.

```bash
uv run python -m air65.train --minutes 8 --out runs/mine.pt
uv run python -m air65.evaluate runs/mine.pt
```

If training is interrupted, run it again with `--resume`.

| 1,000 different drones, ten laps each | First policy | This one | Its typical lap |
| --- | ---: | ---: | ---: |
| The set the first policy's training was adjusted on | 70 | 989 | 2.60 s |
| A fresh set | 82 | 991 | 2.60 s |
| Another fresh set | not run | 991 | 2.60 s |
| A smaller room, 6.5 by 5 m | not run | 990 | 1.85 s |
| The first set, without delays, errors or differences | 999 | 951 | 2.60 s |

It does a little worse without delays, because it never trained without them. Repeating a test can
move the count by one or so.

The delays are in line with tAInyPilot's 36 to 70 ms. The other ranges are guesses until there is a
drone to measure. Its speed, tilt and height are late but otherwise exact; stages 6 and 7 replace
them with what the camera can work out.

## The window

In `live.py` all drones share a track and start again after a crash. Each is a streak of light:
brighter where it is fast, paler where many fly together, and orange if it ends in a crash. Around
them stands what has happened since the track was chosen:

- How many get through three laps. Crashes come early in a flight and finishes late, so this
  multiplies the shares that get past each gate, rather than counting flights.
- How long three laps take, beside the real records of tAInyPilot and the best human.
- For each gate, its share of the crashes, and how much longer a typical drone takes to get there
  than the fastest one. The places where they crash glow orange, and the worst two gates are named.
- The last lap of the fastest run, in blue.

The last half minute can be wound back by dragging the line at the bottom. Clicking a crash replays
it in slow motion from behind the drone, clicking a gate shows its numbers, and clicking a drone
follows it.

| Key | What it does |
| --- | --- |
| Space | Pause, or go on |
| Left, Right | Back or on by half a second |
| `,` and `.` | Back or on by one moment |
| L | Back to live |
| X | Replay the last crash, at the chosen gate if there is one. Again: the one before |
| F | Replay the fastest three laps of the last half minute |
| 1 to 4, T | The track |
| C | The view: from around, from behind a drone, or from above |
| W, A, S, D, Q, E | Move the view. Dragging turns it, or moves it with the right button |
| R | Put the view back |
| N | Follow the next drone |
| +, - | Speed |
| Up, Down | Longer or shorter streaks |
| M | Show or hide the crash places and the fastest lap |
| H | Show or hide the numbers |
| F11 | Full screen |

## Watching it learn

On the gates, `live.py` flies copies of one policy, kept while it was learning, so that you can see
it go from falling over to racing. The captions say how long it has practised and how the score
grew. Click the curve to go to a stage, or use `[` and `]`. P plays them one after the other.

These are real flights, with the delays, errors and differences above, but not by camera. In training
the policy also tries things at random, which is left out here.

The training of `real.pt` kept no copies, so `policies/learning.pt` is from a repeat of it with the
same settings. The graphics card was shared at the time, so it got through 521 updates in its eight
minutes, not 1,407. Its last copy flew ten clean laps on 988 of 1,000 unseen tracks. To make another:

```bash
uv run python -m air65.train --minutes 8 --out runs/mine.pt --keep-history runs/history.pt
uv run python -m air65.history runs/history.pt        # measures each copy, for the chart
uv run --group live python -m air65.live --track gates --history runs/history.pt
```

## The camera and the gate detector

The simulated camera has a 160° lens tilted up 32°, and gives 320 by 240 pictures with motion blur,
lines read one after another, on-screen text and analog snow. Every training picture has its own
made-up room, light and gate colour.

The detector finds the corners of each gate's opening, and says which way the middle of that gate
is, so that corners can be put together into gates. `policies/detector.pt` learned in 15 minutes:

```bash
uv run python -m air65.train_detector --minutes 15 --out runs/detector.pt
uv run python -m air65.train_detector --test runs/detector.pt
```

Tested on 2,048 pictures a row, with tracks, wall patterns and kinds of light that training never
used:

| Radio link | Corners found | Its answers that are real | Typical error |
| --- | ---: | ---: | ---: |
| Good | 87 % | 94 % | 0.45 px |
| A mixture | 79 % | 92 % | 0.50 px |
| Poor | 78 % | 92 % | 0.56 px |
| Awful | 53 % | 87 % | 0.79 px |

A corner counts as found within 3 pixels. Corners under the on-screen text, and gates painted like
the wall behind them, count as missed. Gates that look smaller than 5 pixels are left out. With a
good link it finds 91 % within 2 m and 64 % beyond 6 m. Of the corners it finds, over 99 % point to
the right gate. One picture takes about 2 ms on an RTX 4090.

It has never seen a real picture. It will probably need some real footage before it works on the
drone.

## Flying by camera

`estimator.py` is a Kalman filter: nothing in it is learned. Between pictures it flies the
simulator's model of a typical Air65 with the sticks that were sent, and each picture pulls that
guess towards the gate corners that were seen. It is given a map of the gates, the battery's voltage
and a rough starting place. It is not told how strong its drone is or how late the sticks arrive,
and works both out in flight.

`policies/seeing.pt` started from `policies/real.pt` and practised for 35 minutes on what the filter
works out:

```bash
uv run python -m air65.train --by-camera --minutes 15 --drones 8192 --carry-on policies/real.pt --out runs/a.pt
uv run python -m air65.train --by-camera --minutes 20 --drones 8192 --entropy 0.001 --seed 1 --carry-on runs/a.pt --out runs/b.pt
uv run python -m air65.seeing runs/b.pt
```

Ten laps from a standstill, 1,000 different drones, each on its own unseen track, with the delays
and errors above:

| Set | `real.pt`, no practice by camera | After 15 minutes | `seeing.pt` |
| --- | ---: | ---: | ---: |
| 0 | not run | 909 | 943 |
| 1 | 776 | 923 | 959 |
| 2 | not run | 926 | 943 |
| 3 | not run | 901 | 927 |

A typical lap takes 2.65 s. The filter is typically 6 cm, 0.2 m/s and 1.4° out, and 95 % of the
time within 13 cm. About 5 cm is to be expected, as the map it is given is itself 3 cm out each way.

Drawing every picture for 1,000 drones would take over an hour, so those tests use a stand-in that
finds, misses, shifts and invents corners as often as the real detector was measured to, with a
fairly good radio link and orange gates. With every picture really drawn and the real detector, the
policy after 15 minutes flew three laps with 61 of 64 drones, and the filter's errors were the same:

```bash
uv run python -m air65.seeing policies/seeing.pt --draw
```

Gates have to stand out from the walls. In rooms where they may have any colour, the detector hardly
ever finds 3.6 % of them, against 1.5 % of orange ones.

## The whole flight

After its last lap the drone brakes along the track's line, stops before the next gate, sinks at
0.35 m/s until it must be standing on the floor, and stops its motors. `landing.py` does that with a
simple controller, not the policy, on what the filter works out. It counts as landed if it touches
the floor at under 1.2 m/s down and 0.6 m/s sideways, less than 25° from level.

Take-off, ten laps and landing, by camera with the stand-in detector, 1,000 drones in each set:

| Set | Ten clean laps | And landed |
| --- | ---: | ---: |
| 0 | 944 | 942 |
| 1 | 959 | 958 |
| 2 | 943 | 943 |

With every picture really drawn and the real detector, 60 of 64 drones flew ten clean laps, and all of
those landed. The filter's errors were the same as with the stand-in. Each drone keeps its camera's
exposure, colours and on-screen text for a whole flight. Only the radio's noise is new in each
picture.

```bash
uv run python -m air65.seeing policies/seeing.pt            # 1,000 drones, stand-in detector
uv run python -m air65.seeing policies/seeing.pt --draw     # 64 drones, every picture drawn
uv run python -m air65.realtime policies/seeing.pt          # is the computer quick enough?
```

It is, on an RTX 4090. For one drone, a picture takes 4.3 ms from the receiver to new sticks, and 99
in 100 take under 12.1 ms. There are 16.7 ms between pictures. Between pictures, new sticks take
1.4 ms of the 10 ms there are. Capturing real video and sending to a real radio come on top.

In the window of `solo.py`, the first drone flies on the corners the detector finds in the video that is shown.
The others use the stand-in. The simulator flies up to 0.2 s ahead of what is shown.

The drone's own map, in pale blue, is laid over the real gates as one piece. It has its own zero and
north, which drift a little. That does no harm, as the drone flies by where things are from itself.

## A track nobody told it about

With `--find-gates` the drone gets no map. It only knows that it stands on the floor, and how large
the gates' openings are.

1. It rises to 1.1 m and looks once all the way round. With `--loop` it looks from a loop round the
   whole room instead, 0.6 m from the walls. It then has to be told the room's size and where in it
   it stands.
2. When it sees four corners that make a gate, the gate goes on its map. How tall each edge looks
   gives where the gate is and which way it faces. From then on, the filter works out its own place
   and the gates' places together, and each picture improves both.
3. It flies slowly, at 1.2 m/s, from gate to gate. The next gate is the one with the easiest path
   from here, which also gives the way through. On 4,000 random tracks that gives the right order for
   all but one in 5,000. If it sees no gate to go to, it stops and looks round again. So which way
   round it goes depends on how it is put down: facing the first gate, the way it should race.
4. Back at the first gate, it goes over its choices again with the whole map. If it would now choose
   otherwise, it flies another slow lap.
5. Then `policies/seeing.pt` flies ten fast laps on that map, and it lands.

From far off, a gate turned a little to the left looks like one turned as much to the right. The
filter keeps count of which of the two fits better, and changes its mind when it has to. Without
that, one drone in six lost its way on the slow lap.

The detector also takes a poster or a spot on a wall for a gate now and then. So a gate only counts
once a handful of pictures have shown it, and it is dropped again if it should be in clear view and
isn't seen. The stand-in makes no such mistakes, so only the test with every picture drawn showed
the need for it.

All of it, 1,000 drones in each set, each on its own unseen track:

| Set | Slow lap, ten fast laps, landed | Of the tracks the detector can see all of |
| --- | ---: | ---: |
| 0 | 859 | 859 of 946 |
| 1 | 868 | 868 of 956 |
| 2 | 875 | 875 of 947 |

The detector is blind to about 1.5 % of gates, such as those before a wall of the same colour. The
stand-in copies that. A track with such a gate can't be mapped, so the last column leaves those
tracks out.

With every picture drawn and the real detector, 52 of 64 drones flew it all and landed on tracks the
code had never been tried on (`--set 3`). On the first 64 it was 61, but the rule about posters was
made while looking at those, so that number is too kind. The filter's typical position error was
8.2 cm, against 6.3 cm when it is told where the gates are.

Looking from a loop round the room works better than turning on the spot. These are the same tracks
and drones, and both may take 60 s from gate to gate:

| Set | On the spot, landed | With `--loop`, landed |
| --- | ---: | ---: |
| 0 | 863 | 905 |
| 1 | 868 | 920 |
| 2 | 875 | 899 |
| 3, 64 drones, every picture drawn | 52 | 55 |

The drawn set is too small to tell them apart by itself, and there turning on the spot had 30 s. The
loop takes about 20 s longer, and only works if the room's size and the starting place are known.
`solo.py` flies the loop.

```bash
uv run python -m air65.seeing policies/seeing.pt --find-gates          # stand-in detector
uv run python -m air65.seeing policies/seeing.pt --loop                # and a loop round the room first
uv run python -m air65.seeing policies/seeing.pt --find-gates --draw   # every picture drawn
```

## Racing round pipes

The tracks people race these drones on are built from plastic pipe. The gates are one pipe wide,
61 cm, and stand close together. Two such tracks are in `circuits.json`, Track 1 and Track 2 of
[RaceGOW](https://racegow.com) 6, with 12 and 14 gates. Coloured joints hold the pipes together, and
they are what the drone looks for: from across the room a pipe is hardly wider than a pixel, but a
joint is a spot in a colour that few rooms have.

**The order of the gates belongs to the track.** The policy is told where the next few are and which
way to go through them, the nearest pipes, and a rough line that it may leave when another way is
quicker. Nothing limits its speed. It earns one point for each metre along that line and half a
point for each gate, and loses five in a crash.

**A gate counts** when the middle of the drone goes through its opening the right way, and only if it
is the next one. Touching a pipe, a joint or the floor, or leaving the room, is a crash, and three
seconds without a gate is giving up. A run is three laps in a row, as in RaceGOW.

**By camera** it knows where it is from the joints it sees, the plan of the track and the sticks it
sent, with the filter that flies the other tracks. It counts the gates itself, as nothing on a real
track would tell it. As before, a stand-in for the detector makes the same mistakes, and `--draw`
draws every picture and uses the real one.

**It looks ahead.** The last picture is 50 to 90 ms old when it arrives, and the sticks take another
10 to 30 ms. By then a racing drone is 40 cm further. `ahead.py` flies the filter's model on with
everything that was sent since, which leaves an error of 4 cm. So a policy can first practise without
any delay, which is quick, and then by camera:

```bash
RACE="--circuits track1 track2 --tune air65-ii-racing"
uv run python -m air65.train_circuit $RACE --look-ahead --updates 3000 --out runs/told.pt
uv run python -m air65.train_circuit $RACE --by-camera --carry-on runs/told.pt --updates 2500 \
    --drones 32768 --entropy 0.003 --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 \
    --out runs/mine.pt
uv run python -m air65.replay runs/mine.pt --by-camera --circuit track2 --tune air65-ii-racing \
    --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 --out race.html
```

The options after `--entropy` say what the drone is like. `--tune` takes the settings of its flight
controller: a name, or a file with what `diff all` printed. `--video` and `--sticks` are the shortest
and the longest delays, in frames of 10 ms. `--measured-to 1` says that each drone's whole delay was
measured beforehand, to within a frame. That matters: a drone whose delay is 15 ms or more from what
the filter takes it for often gets lost as it takes off.

Ten laps from a standstill with those options, by 1,000 different drones on each track, in the
simulator:

| | Track 1 | Track 2 |
| --- | ---: | ---: |
| Flew ten clean laps | 770 | 830 |
| Three laps in a row, typically | 9.29 s | 10.67 s |
| and the best of them all | 8.49 s | 10.01 s |
| A policy that doesn't look ahead: ten clean laps | 360 | 314 |
| Three laps in a row, typically | 10.40 s | 13.70 s |
| The best a person has flown, with a real drone | 10.667 s | 12.467 s |

With every picture drawn and the real detector it was as fast, and 46 and 53 of 64 drones flew ten
clean laps. No real drone has flown any of this yet. The policy in that table isn't in `policies/`:
`pipes.pt` is an older one, which practised with the shorter delays of `REAL` and doesn't look ahead.

`--random 500` adds made-up tracks: rings and figures of eight with four to eight gates, some with a
loop over a gate or a box to dive into. A policy that practised on 1,000 of them flew ten clean laps
with 617 of 1,000 drones on 200 others, told where it was.

## Flight logs

```bash
uv run python -m air65.seeing policies/seeing.pt --drones 24 --laps 3 --log logs --logged 2
uv run python -m air65.debrief logs/A.jsonl                    # numbers and events
uv run python -m air65.debrief logs/A.jsonl logs/B.jsonl       # two flights side by side
uv run python -m air65.debrief logs/A.jsonl --page flight.html # a page that replays it
uv run python -m air65.debrief logs/A.jsonl --again            # what today's filter makes of it
```

A log has a line for every picture (when it arrived, and the corners found in it), every radio frame
(where the drone thought it was, and the sticks it was sent), every change of its map, and every
event: gates, lost video, no gates in sight, crashes, landings. It is JSON, about 80 kB for each second of flight. A
separate thread writes it, so a slow disk can't hold up the flight, and a program that dies leaves
all but the last moments. `flightlog.py` lists what is in it. The pictures themselves are not kept.

The debrief also flies the simulated drone from many moments of the flight on the sticks that were
sent, for 0.3 s each, and says where it ends up compared with the log. In tests on the simulator it told
drones with 12 % more thrust, and with more drag, from typical ones. Motors twice as slow barely
showed.

To watch a flight again, beside another one:

```bash
uv run --group live python -m air65.flown                            # the newest real flight in logs/
uv run --group live python -m air65.flown logs/real.jsonl logs/simulated.jsonl
```

Without names it takes the newest real flight, or the newest flight if none is real, and looks for
one of another kind round the same gates to put beside it. (`air65.remote --simulate --log logs`
flies one round any track.) The first is magenta and the second blue,
and both clocks start at their first gate. The window has both routes, the numbers of the debrief
side by side, the corners the drone found in its last picture, its sticks, its speed over time, and
the seconds the first flight lost or gained at each gate. A drone is drawn where it believed it was,
because a real one knows no better.

| Key | What it does |
| --- | --- |
| Space | Pause, and start again from the beginning at the end |
| Left, Right | Wind half a second (or drag the film) |
| `,` `.` | One hundredth of a second back or on |
| `[` `]` | The event before or after this moment |
| N | Look at the other drone |
| C | From around, from behind, from above |
| `+` `-` | Speed |
| W A S D Q E | Move the view; drag to turn it, wheel to zoom |
| H, F11 | Hide the numbers, whole screen |

`--again` shows the logged pictures and sticks to the filter as it is now, so a change to it can be
tried on flights that have already been flown.

`flightlog.py` and `debrief.py` don't know whether a flight was real. `remote.py` writes the same logs
for a real drone, only without the part that says where it truly was.

## A real drone

**No real drone, radio or video receiver has been connected to this yet.** It was written from the
published specifications and tested against stand-ins.

```bash
uv run python -m air65.remote policies/seeing.pt --simulate --laps 3 --log logs   # no hardware needed
cp real.example.toml my-drone.toml                                                # then fill it in
uv run python -m air65.remote policies/pipes.pt --circuit track1 --setup my-drone.toml --video-only
uv run python -m air65.remote policies/pipes.pt --circuit track1 --setup my-drone.toml --log logs
```

`remote.py` flies anything that gives pictures and takes sticks. There are two such things:

- **The real one.** `receiver.py` has ffmpeg read any capture device it knows, on Linux or Windows, and
  takes interlaced frames apart into single fields. `radio.py` sends the sticks 250 times a second to an
  ExpressLRS module on a serial port, in its own language, CRSF, and reads the drone's telemetry.
- **A stand-in** (`stand_in.py`), which is a simulated drone with everything in between: late pictures,
  sticks rounded to CRSF's steps, Betaflight's rules for arming, and BETAFPV's own tune. With `--draw`
  it draws each picture for the detector to look at.

One drone flies on the processor, where it takes 2.4 to 4 ms for each 10 ms of flight, of which 2 to 2.4 are the
pilot's. A graphics card is about 20 times slower at this, and only worth it for the detector, which
takes 11 to 33 ms a picture without one. It starts with some seconds of compiling, which needs g++.

The motors stop, and don't start again, when

- the pilot program hangs, crashes or is killed. Another process does the sending, and it notices within
  0.1 s. Without it the radio module would repeat the last sticks for a second.
- the video stops for 0.3 s, or for 0.5 s shows something other than what the pilot expects, as after a
  crash. In 11 crashes of the stand-in among pipes the motors stopped after 0.4 s typically, and 2.3 s at worst.
- the drone goes quiet, says it has switched its motors off, or is tilted very differently from what
  the pilot believes; or its battery is empty.
- the pilot believes it is outside the room, falls behind, or has flown for two minutes.
- someone presses Enter.

**Stopping means that it drops.** For the first runs take the propellers off, and later put a net or a
mattress under it.

What is still missing or unknown:

- How late the video really is. `late_s` has to be measured; the policies learned with at most 50 ms.
- The lens, which needs a calibration, and whether the detector finds anything in real video. It has
  only seen drawn pictures.
- The serial speed. ExpressLRS 3 modules want CRSF on their own pins, and take it over USB only from
  version 4, or with the pins reassigned.
- The mode switches are as BETAFPV sets them. Compare them with the Modes tab in Betaflight first.
- WSL doesn't see USB devices by itself. Running it on Windows itself should work, but hasn't been tried.
- There is no landing among pipes, only motors off, and no way yet to say where real gates stand.

### Turn rates for the computer

The policies learned with the first Air65's turn rates. The Air65 II Racing [comes with
others](https://whooptool.com/samples/air65ii-racing), and in the simulator the pipe pilot can't fly with
those. So the drone gets a rate profile that only the computer uses, and by hand it flies as it always did.

1. In Betaflight's command line, type `diff all` and save what it prints as `my-drone.txt`. That is also
   the way back.
2. `uv run python -m air65.rates my-drone.txt` prints the lines to paste there. It refuses if the drone
   already uses what it needs: AUX5, and rate profiles 2 and 3.
3. Take the propellers off and look at the Receiver and PID Tuning tabs. While the computer transmits, AUX5
   should be at 2000 and rate profile 3 in use. With your own radio it should be profile 1, or 2,
   which is a copy of it. Don't put a switch of your own radio on AUX5.

The profile only counts while AUX5 arrives. ExpressLRS leaves it out in its 8ch mode; Hybrid and Wide send
it. `remote.py` can't see which profile the drone is using, so step 3 matters.

This changes only how far a stick turns the drone. A policy also has to be able to fly with the drone's gains,
as below.

### Does the pilot fit the drone?

```bash
uv run python -m air65.preflight my-drone.txt --policy policies/pipes.pt --circuit track1
```

This first reads the settings and lists what is in the way: another Betaflight than 4.5, an arm switch that
isn't on AUX1, a mode that levels the drone by itself, no turn rates for the computer, telemetry that is off,
and so on. Then 60 simulated drones with those settings, that camera angle and that video delay fly the laps,
and at least 48 of them have to finish. That takes 10 to 30 seconds on the processor. `remote.py` does both
before it asks to start the motors, and won't fly if either fails. It can only know the settings in the file,
so save a new one after every change to the drone.

Training can use the same file: `python -m air65.train_circuit --tune my-drone.txt --camera-deg 35`.

### Its factory settings

A listing of a new Air65's settings, [published by Oscar
Liang](https://intofpv.com/t-cli-dump-for-betafpv-air65-1s-65mm-whoop), agrees with the simulator on
the rates, motor idle and stick smoothing. It differs in two ways:

- **Its propellers turn the other way**, with the front left one counterclockwise. The simulator now has
  that too. It never affected which way the drone yaws.
- **Its gains are about six times higher.** In roll and pitch it is as quick as the simulated one, and it reaches
  a yaw rate in 20 ms instead of 70. `FACTORY_TUNE` in `params.py` has its numbers. Training still uses
  the old ones.

**Don't fly a policy that learned with the old gains on a drone with the factory ones.** The gate pilot
hardly minds: of 200 simulated drones flying three laps by camera on unseen tracks, 187 made it as it
was, 187 with the propellers turned round, and 183 with the factory tune. A pipe pilot does: in a test
of 1,000 drones a track, clean finishers fell from 775 to 202 on one track and from 756 to 321 on the
other. Pilots for the real drone have to learn with `FACTORY_TUNE`.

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

Not modelled: the drone's angle mode and failsafe, gyro noise, air moving near walls and the
floor, and bouncing. Touching the ground in flight counts as a crash.

## Licence

[MIT](LICENSE). The physics and controller are ported from `drone-project`, also MIT.
