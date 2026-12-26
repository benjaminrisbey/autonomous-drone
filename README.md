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

`uv run ruff check` holds the code to the rules that `pyproject.toml` lists, which says beside each
one it leaves out why. One of them asks every function in the package to say what it takes and what
it gives back. The tests and the Blender scripts in `model/` need not.

`uv run --group live ty check` checks the types, as `pyproject.toml` tells it to. It needs the
windows' library installed to read their code, hence the group.

GitHub checks every push to `main` and every pull request: the formatting, `ruff`, the order of the
folders, the types, and the tests, which are shared out over three machines. They have no graphics
card, no `drone-project` and no built `video-sender`, so they skip the tests that need one of them.
For any other branch the checks are started by hand: `gh workflow run checks.yml --ref BRANCH`.

The programs run from this checkout, started at its top. The trained pilots are in `policies/`,
beside the code and not inside the package, so a wheel built from here would have the code and no
pilots. `runs/`, `logs/` and `labels/` are looked for where a program is started.

Watch a thousand drones at once in a Raylib window, with what they get wrong and where they lose
time:

```bash
uv run --group live air65 live                  # on RaceGOW Track 1, built from pipes
uv run --group live air65 live --track gates    # learning, from the first try on
```

The keys 1 to 7 switch between RaceGOW's Track 1 and Track 2, made-up pipe tracks, gates, and the three
[tracks to start with](#the-first-flights), orbit, box and clover. 3 or 4 again gives another one. The made-up ones are flown by `policies/any-pipes.pt`, which practised on
1,000 other made-up tracks. More about the window [below](#the-window).

Tracks 1 and 2 are flown by the newest pilot, if a training has left one in `runs/latest/`: `pipes.pt`,
and `pipes.json` with the drone and the delays it learned with, which the window then uses as well.
Otherwise, or if the window can't give it all that, `policies/pipes.pt` flies them. The window says
which pilot it is. The tracks to start with have theirs in `runs/latest-starter/`, in two files with the same
names, or else `any-pipes.pt` flies them. That pilot races: a real drone's first laps are flown slowly, without
it.

Or watch a dozen of them race by camera, with the first one's video, the map it makes, and every lap:

```bash
uv run --group live air65 solo              # P changes the pilot, T the track
```

Click a drone in the list to follow it. `--room 6.5 5 2.4` sets the room's length, width and height.

## What's here

The code is in `src/air65`, in thirteen folders. They are in an order, and each uses only the ones
before it, which `uv run lint-imports` checks. Every program is started as `uv run air65 <name>`, and
`uv run air65` lists them all.

| Folder | What |
| --- | --- |
| `physics/` | The drone itself: its numbers, its flight controller, and the simulator, slow and fast |
| `tracks/` | Rooms, gates and circuits of pipes, and the rules of a race round them |
| `vision/` | What the drone's camera sees: drawing it, what the radio does to it, and finding gates in it |
| `hardware/` | A real drone's side: its radio, its video and its settings |
| `pilots/` | What flies a drone: the scripted pilot, the learned one, and what real life does to them |
| `navigation/` | Flying by camera: where the drone is, where the gates are, and the pilot for first flights |
| `records/` | What is kept of a flight, its log and its video, and what they tell afterwards |
| `trials/` | Trying trained pilots out: on unseen tracks, by camera, against the clock, and on a page |
| `training/` | Teaching policies and detectors, and marking real video for a detector to learn from |
| `flight/` | Flying one drone from the computer, real or simulated, and what is checked before |
| `clusters/` | Sending trainings to a cluster of other machines or to Modal, and bringing back what they write |
| `dashboard/` | The site in the browser: every training, the flights to play back, and the ground station's page |
| `windows/` | The Raylib windows: many drones learning and racing, a few by camera, and logged flights |

| In `physics/` | What |
| --- | --- |
| `sim.py` | Motors, battery and body, for any number of drones |
| `fast.py` | The same simulator, about 50 times quicker for many drones |
| `speed.py` | Measures that |
| `controller.py` | The flight controller's acro mode: sticks to motor commands |
| `params.py` | The drones' numbers, and where each came from |
| `quat.py` | Which way things point and turn, as quaternions |

| In `tracks/` | What |
| --- | --- |
| `course.py` | The room, the oval, and random tracks checked to be flyable |
| `race.py` | The rules: gate passes, lap times, crashes and restarts |
| `circuit.py`, `circuits.json` | Race tracks built from pipes: where the pipes, gates and joints are |
| `random_circuits.py` | Made-up ones |
| `circuit_race.py` | Their rules |
| `ground.py` | Puts drones on the floor where a real one would stand |

| In `vision/` | What |
| --- | --- |
| `camera.py` | The lens, and where things appear in the picture |
| `render.py` | Draws what the camera sees, in made-up rooms |
| `real_rooms.py` | Real rooms instead, from 360-degree photos |
| `pipework.py` | What it sees of pipes and their joints |
| `video.py` | What the camera and the analog radio do to it |
| `detector.py` | The network that finds gate corners |

| In `hardware/` | What |
| --- | --- |
| `crsf.py`, `betaflight.py` | The radio's language, and how the flight controller takes sticks and switches |
| `receiver.py`, `radio.py` | Video in from a real drone, and sticks out to it |
| `clock_in_video.py` | How late that video is, with the test picture of `video-sender/` |
| `settings.py` | Reads a real drone's settings, for the simulator, `rates.py` and `preflight.py` |
| `rates.py` | Prints the settings that give a drone turn rates for flights by computer |
| `setup.py` | Reads a setup file such as `real.example.toml` |

| In `pilots/` | What |
| --- | --- |
| `pilot.py` | The scripted pilot |
| `policy.py` | The learned pilot: what it is told, and the network |
| `real.py` | Delays, wrong gate positions, and drones that differ |
| `circuit_link.py` | What a policy is told on a circuit of pipes, and how late and wrong that is |
| `options.py` | The options that tell a program what its drones are like |

| In `navigation/` | What |
| --- | --- |
| `estimator.py` | The filter that works out position, speed and tilt, and where a track's joints really stand |
| `matching.py`, `kalman.py` | Its two steps with each picture: which answer is which joint, and what follows from that |
| `slopes.py` | What it keeps track of, and what errors in that do in the picture |
| `eyes.py` | Each drone's camera, and a quick stand-in for the detector |
| `sight.py` | Flying by camera: from what was found in the pictures to the sticks |
| `joint_sight.py` | Flying round pipes by camera |
| `ahead.py` | Where the drone will be when its sticks take effect |
| `mapping.py` | The slow first lap: looking round, and which gate comes next |
| `landing.py` | Braking after the last gate, and landing |
| `careful.py`, `foresee.py`, `standing.py` | Taking off, hovering, slow laps and landing, for first flights |

| In `records/` | What |
| --- | --- |
| `blackbox.py` | Reads the blackbox files of Betaflight |
| `flightlog.py` | Writes and reads flight logs, the same for simulated and real flights |
| `recorder.py` | Fills them from a pilot that flies by camera |
| `footage.py` | Keeps the video next to the flight's log, and records flights by hand |
| `drive.py` | Copies of flight logs in Google Drive |
| `debrief.py`, `flight.html` | What happened in a flight, compared with the simulator or another flight |
| `pair.py` | Puts two logged flights on one clock |
| `fit.py` | Works out from flight logs how late a drone obeys, how strong it is and more |
| `pages.py` | Web pages that work as one file, for the debrief and the replay |

| In `trials/` | What |
| --- | --- |
| `evaluate.py` | Testing a policy on unseen tracks |
| `seeing.py` | Testing one that flies by camera |
| `racers.py` | Racing one round pipes, and how it did |
| `places.py` | Where on the track its drones ended that did not get round |
| `pipe_pilots.py` | Which trained pilot flies round pipes, and what it needs |
| `replay.py`, `replay.html` | A page that replays a race, with slow motion |
| `best_run.py`, `best_film.py` | Finds the best run of a pilot, keeps all there is to see of it, and draws its film |
| `playable.py` | The flights that the page "Flights" can play: kept runs, logs and blackbox files |
| `filing.py` | Files logs in folders by track, passed and failed |
| `score.py` | Whether a flight passed, and its score out of 100 with what it was given for |
| `backdrop.py` | The one room that flights are shown in, made ready for the browser |
| `sheets.py` | The pictures that the network got in a flight, many on a sheet |
| `redrawn.py` | Draws the pictures of a simulated flight afterwards, from its log |
| `logged_run.py` | Turns a flight log into what the page plays |
| `blackbox_run.py` | Flies the sticks of a Betaflight blackbox file in the simulator, beside what the drone did |
| `realtime.py` | Times the work for one drone, from a picture to the sticks |

| In `training/` | What |
| --- | --- |
| `ppo.py` | Learning by trying, for any kind of race |
| `train.py` | Teaching a policy to race through gates |
| `train_circuit.py` | Teaching a policy to race round pipes, and testing it |
| `train_detector.py`, `train_joints.py` | Teaching the detectors of gate corners and of joints, and testing them |
| `rooms.py`, `rooms.toml` | Fetches those photos, and which rooms they are |
| `detector_figures.py` | Measures a detector's mistakes, for the stand-in that makes the same ones |
| `marking.py`, `tracing.py`, `labels.py`, `labels.html` | Turn a real video into pictures the detector can learn from |
| `measuring.py` | Measures from a video where a track's joints really stand |
| `history.py` | Copies of a policy as it learns, and how well each flies |
| `rival.py` | Gives a training up that falls far behind an earlier one |
| `journal.py` | What a training notes beside its pilot: where it came from, and how its learning went |
| `logs.py` | Reads what a training printed |
| `saving.py` | Saves a whole file or none of it |

| In `flight/` | What |
| --- | --- |
| `remote.py` | Flies one drone, real or stand-in, and stops it when something is wrong |
| `stand_in.py` | A simulated drone behind the same connections |
| `preflight.py` | Says what keeps the pilot from flying a drone as it is set |
| `rehearsal.py` | The same flight by many simulated drones first, from where the real one stands |

| In `clusters/` | What |
| --- | --- |
| `cluster.py` | The program: about, send, fetch and stop |
| `site.py`, `batch.py` | Read what is particular to a cluster, and which trainings to run |
| `send.py`, `fetch.py`, `far.py` | Code, packages and jobs to there, results to here, and the ssh and rsync that carry them |
| `slurm.py` | All that is particular to Slurm: the job, the queue and its answers |
| `cluster_job.py`, `record.py` | What a job there does with its training, and what it writes down about it |
| `telling.py` | Sends a training's files from there to the site on the internet, while the computer at home may be off |
| `modal.py`, `modal_site.py`, `modal_far.py` | The same on Modal: the program, its settings and prices, and all that is asked of Modal |

| In `dashboard/` | What |
| --- | --- |
| `dashboard.py`, `page/` | The program that answers the page, and the page itself, with Fly |
| `flying.py` | Starts the ground station from the page, and shows its flights to other devices |
| `runs.py`, `saved.py` | Every training in the folders of runs, from the log it prints and the files it saves |
| `fetched.py` | The trainings of other machines, as `air65 cluster fetch` brings them here |
| `lessons.py`, `words.py` | What a training was told, and times and numbers, in plain words |
| `airtime.py` | How long the simulated drones have flown in training |
| `shown.py`, `pilots.py`, `guide.py` | What the screens show of a training, of the tested pilots, and of how the learning works |
| `machine.py`, `past.py` | The graphics card, processor, memory and disk, now and through the last day, and which trainings are running |
| `gauges.py` | What there is to say of each of those numbers, in plain words |
| `jobs.py`, `flights.py`, `replays.py` | The flights that the screens ask for, and the replays there are |
| `fly_again.py` | Flies a finished pilot again on the processor, as its own test flew it |
| `logbook.py` | Makes flight logs of new pilots, files all logs and copies them to Google Drive |
| `publish.py`, `door.py` | Send the site on the internet its files, and ask for its password |

| In `windows/` | What |
| --- | --- |
| `live.py`, `grounds.py` | The Raylib window with many drones, and the tracks it shows |
| `airfield.py` | The program of their own that those drones fly in |
| `tally.py`, `insight.py` | What it counts for each gate and run, and how it draws that |
| `causes.py`, `margins.py`, `facts.py` | Why the drones crash, how much they have to spare, and how it draws that |
| `aboard.py` | What the followed drone's camera sees |
| `film.py` | Its last half minute, for winding back and replays |
| `crowd.py`, `swarm.py`, `glow.py`, `panels.py` | Flying them for it, drawing them, the glow, and its panels |
| `shaders.py`, `smooth.py` | Lines without gaps on the graphics card, and letters, bars and curves with clean edges |
| `solo.py` | The Raylib window with a few that fly by camera |
| `viewer.py`, `feed.py` | The flights that window shows, and the drone's video |
| `flown.py` | The Raylib window with a logged flight beside another |
| `window.py` | What the windows have in common |

| Elsewhere | What |
| --- | --- |
| `src/air65/cli.py` | The `air65` command, which starts each program by its name |
| `src/air65/paths.py`, `assets/` | Where the trained networks are, and the Air65 in full and as the windows draw it |
| `model/` | The Blender script that makes those two models |
| `cluster.example.toml`, `first-batch.toml` | What a cluster's settings file says, and a small batch to try one with |
| `modal.example.toml`, `modal-trial.toml` | What Modal's settings file says, and one short training to compare its cards with |
| `policies/detector.pt` | The trained detector |
| `policies/joints.pt`, `pipes.pt`, `any-pipes.pt` | The joint detector, a policy for Tracks 1 and 2, and one for made-up ones |
| `policies/joints-made-up.pt` | The joint detector before it saw real rooms |
| `policies/seeing.pt` | The policy that flies on what the filter works out |
| `policies/first.pt` | The first trained policy, which knows no delays |
| `policies/real.pt` | The one trained for real-life conditions |
| `policies/learning.pt` | Copies of one policy as it learned |
| `real.example.toml` | What has to be said about the hardware |
| `video-sender/` | Video from a Wi-Fi adapter on Windows (GPL) |
| `reference/` | A small program that flies `drone-project`'s own C++ quad and controller |
| `tests/` | In folders of the same names as what they test |

```python
import torch
from air65.physics.params import AIR65
from air65.physics.sim import Sim

sim = Sim(AIR65, n=1000, device="cuda")
sticks = torch.tensor([0.0, 0.0, 0.0, 0.5], device="cuda").repeat(1000, 1)
sim.step(sticks)  # 10 ms of flight: roll, pitch, yaw, throttle
```

For training, use `FastSim` from `air65.physics.fast` the same way.

World axes are North-East-Down, so height is `-position[:, 2]`.

## How fast it is

On an RTX 4090, from `uv run air65 speed`, with the physics at 1000 steps a second:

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
uv run air65 train --exact --minutes 5 --out runs/exact.pt
uv run air65 evaluate --exact runs/exact.pt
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
uv run air65 train --minutes 8 --out runs/real.pt
uv run air65 evaluate runs/real.pt
```

If training is interrupted, run it again with `--resume`. Without it, a training doesn't start under a name
that an earlier one has, as it would write over what that learned.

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

Among pipes there is more to know, and I shows or hides it:

- Why they crash, as far as the simulator can tell. The first of these that is true counts. It lost
  its place: in the last half second it was 10 cm or more from where it took itself to be. It was a
  few cm off: it took itself to have at least 1 cm of air left. It flew too close, and knew. Or it
  missed a gate and found none for three seconds. Crashes before a flight's second gate are left
  out, because everybody starts by being thrown into the air.
- For each gate, how close to a pipe a typical drone comes on the way there, and how far it is from
  where it takes itself to be.
- For the followed drone, its speed, the nearest pipe and how wrong it is about its place, over the
  last three seconds. From behind it, a second drone made of green light flies where it takes itself
  to be.
- For a crash that is replayed, what went wrong, how many joints the drone had to steer by, and both
  ways: the one it flew and, dashed, the one it took itself to fly.

V shows or hides what the followed drone's camera sees. The picture is drawn as in training, with a
made-up room, and has a ring round each joint that the drone recognised. It is drawn only as often as
leaves the graphics card enough time for the drones.

The drones fly in a program of their own beside the one that draws, because Python does one thing at
a time and each would keep the other waiting. A thousand fly among pipes, and 4,000 among gates,
where they fly without a camera and that takes less time. `--drones` sets another number. If the
computer can't fly them in real time, the window slows down and says so. On a screen with small
pixels it opens bigger, with everything in it.

| Key | What it does |
| --- | --- |
| Space | Pause, or go on |
| Left, Right | Back or on by half a second |
| `,` and `.` | Back or on by one moment |
| L | Back to live |
| X | Replay the last crash, at the chosen gate if there is one. Again: the one before |
| F | Replay the fastest three laps of the last half minute |
| 1 to 7, T | The track |
| C | The view: from around, from behind a drone, through its eyes, or from above |
| I | Show or hide why they crash and how much they have to spare |
| V | Show or hide the picture of the followed drone's camera |
| K | Mark where drones come closer than 6 cm to a pipe, in white, or are more than 5 cm wrong about their place, in green |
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
uv run air65 train --minutes 8 --out runs/learning.pt --keep-history runs/history.pt
uv run air65 history runs/history.pt        # measures each copy, for the chart
uv run --group live air65 live --track gates --history runs/history.pt
```

## The camera and the gate detector

The simulated camera has a 160° lens tilted up 32°, and gives 320 by 240 pictures with motion blur,
lines read one after another, on-screen text and analog snow. Every training picture has its own
made-up room, light and gate colour.

The detector finds the corners of each gate's opening, and says which way the middle of that gate
is, so that corners can be put together into gates. `policies/detector.pt` learned in 15 minutes:

```bash
uv run air65 train-detector --minutes 15 --out runs/detector.pt
uv run air65 train-detector --test runs/detector.pt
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
and a rough starting place. It is not told how strong its drone is, how much the air slows it or how
late the sticks arrive, and works all three out in flight. The drag took it from 86.5 % to 90.3 % of
drones finishing ten laps of Track 1 by camera, and from 90.1 % to 92.3 % on Track 2.

`policies/seeing.pt` started from `policies/real.pt` and practised for 35 minutes on what the filter
works out:

```bash
uv run air65 train --by-camera --minutes 15 --drones 8192 --carry-on policies/real.pt --out runs/a.pt
uv run air65 train --by-camera --minutes 20 --drones 8192 --entropy 0.001 --seed 1 --carry-on runs/a.pt --out runs/b.pt
uv run air65 seeing runs/b.pt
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
uv run air65 seeing policies/seeing.pt --draw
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
uv run air65 seeing policies/seeing.pt            # 1,000 drones, stand-in detector
uv run air65 seeing policies/seeing.pt --draw     # 64 drones, every picture drawn
uv run air65 realtime policies/seeing.pt          # is the computer quick enough?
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
uv run air65 seeing policies/seeing.pt --find-gates          # stand-in detector
uv run air65 seeing policies/seeing.pt --loop                # and a loop round the room first
uv run air65 seeing policies/seeing.pt --find-gates --draw   # every picture drawn
```

## Racing round pipes

The tracks people race these drones on are built from plastic pipe. The gates are one pipe wide,
61 cm, and stand close together. Five such tracks are in `circuits.json`, beside three simpler ones for
[first flights](#the-first-flights): Tracks 1 to 5 of
[RaceGOW](https://racegow.com) 6, with 12, 14, 15, 11 and 13 gates. Of these, `policies/pipes.pt` has
only practised on the first two. Coloured joints hold the pipes together, and they are what the drone
looks for: from across the room a pipe is hardly wider than a pixel, but a joint is a spot in a
colour that few rooms have.

**The order of the gates belongs to the track.** The policy is told where the next few are and which
way to go through them, the nearest pipes, and a rough line that it may leave when another way is
quicker. Nothing limits its speed. It earns one point for each metre along that line and half a
point for each gate, and loses five in a crash.

**A gate counts** when the middle of the drone goes through its opening the right way, and only if it
is the next one. Touching a pipe, a joint or the floor, or leaving the room, is a crash, and three
seconds without a gate is giving up. A run is three laps in a row, as in RaceGOW. Twice in a lap of
Tracks 3, 4 and 5 people may choose to go over a post or beside it. Here only the way that the rough
line goes counts.

**By camera** it knows where it is from the joints it sees, the plan of the track and the sticks it
sent, with the filter that flies the other tracks. It counts the gates itself, as nothing on a real
track would tell it. As before, a stand-in for the detector makes the same mistakes, and `--draw`
draws every picture and uses the real one.

In a hard turn it may see no joint for a fifth of a second, and by then it can be out by as much as
two joints are apart. All joints look alike, and one mistaken for its neighbour puts the drone a pipe's
length away. So `matching.py` follows up the eight likeliest explanations of everything in the picture:
if this spot is that joint, the drone is there, and the other spots have to be those joints. It uses a
spot only if it is the same joint in explanations that together are 99 % likely. Now and then that is
none, and it waits for the next picture.

**It works out where each joint really stands** as it flies. Pipes are never put up exactly by the plan,
so the place of every joint is one of the things the filter keeps track of, and each picture improves
it, along with the drone's own. It only has to be told how far off they typically are.

**It looks ahead.** The last picture is 50 to 90 ms old when it arrives, and the sticks take another
10 to 30 ms. By then a racing drone is 40 cm further. `ahead.py` flies the filter's model on with
everything that was sent since, which leaves an error of 4 cm. So a policy can first practise without
any delay, which is quick, and then by camera:

```bash
RACE="--circuits track1 track2 --tune air65-ii-racing"
uv run air65 train-circuit $RACE --look-ahead --updates 3000 --out runs/told.pt
uv run air65 train-circuit $RACE --by-camera --carry-on runs/told.pt --updates 2500 \
    --drones 32768 --entropy 0.003 --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 \
    --out runs/mine.pt
uv run air65 replay runs/mine.pt --by-camera --circuit track2 --tune air65-ii-racing \
    --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 --out race.html
```

The options after `--entropy` say what the drone is like. `--tune` takes the settings of its flight
controller: a name, or a file with what `diff all` printed. `--video` and `--sticks` are the shortest
and the longest delays, in frames of 10 ms. `--measured-to 1` says that each drone's whole delay was
measured beforehand, to within a frame. That matters: a drone whose delay is 15 ms or more from what
the filter takes it for often gets lost as it takes off. `--camera-off` says how far the camera's
angle may be from `--camera-deg`, half a degree if you don't say. Two degrees cost one flight in six.

**Then it learns to be steady, or quicker still.** Go on from that policy with the same options, a
new name after `--out`, and some of these:

| Option | What it does |
| --- | --- |
| `--standing 0.3` | Three flights in ten start from the floor, as every race does, instead of one in ten |
| `--start-off 1 90` | Those stand up to 1 m from the spot of their track and turned by up to 90°, as a hand puts them down. A pilot that never practised it lost a quarter to a half of its flights from 50 cm off |
| `--crash -15` | A crash costs 15 points instead of 5 |
| `--unsure -10` | Each metre of doubt about where it is costs 10 points a second |
| `--close -3` | A metre flown right beside a pipe costs 3 points, and less the more air there is, up to 12 cm |
| `--missed -15` | Flying past a gate costs 15 points, and the flight ends after a second without a gate instead of three. Otherwise it costs nothing, and pilots that trained long came to miss gates more often than they hit pipes |
| `--guarded` | A flight also ends when no picture has fitted for half a second, which is when the guard of a real drone switches its motors off. That costs what `--missed` says. Only with `--by-camera`. |
| `--pace 4` | Flying faster than 4 m/s costs points. It does not make a policy steadier by itself: kept slow, it cuts corners |
| `--weak-motor 0.15 --freezes 0.2` | A rougher simulator: one motor up to 15 % weaker, and video that stands still for a moment every five seconds |
| `--know-itself` | It is told what the filter works out about its own drone as it flies: how strong it is, how late it obeys, how much the air slows it, and how sure it is of its place |

Not every such attempt turns out well. With `--rival runs/told.log`, the log of an earlier training of the
same tracks in the same conditions, one that goes badly ends early. From half of its updates on (seven
tenths, if it starts from scratch) it is compared with where that one was at the same point, and given up
if it loses more than 2.5 times as many flights at each gate. Its pilot isn't tested then, but nothing is
lost: the last line says how to go on with it.

Ten laps from a standstill, by 2,000 different drones on each track, in the simulator.
The quickest policy practised with `--know-itself`, the steadiest without:

| | Track 1 | Track 2 |
| --- | ---: | ---: |
| The steadiest policy: flew ten clean laps | 97.8 % | 97.7 % |
| The best three laps in a row of its middle drone | 9.32 s | 10.86 s |
| Ten clean laps with a weak motor and video that freezes | 92.5 % | 90.4 % |
| Ten clean laps with joints, pipes and gates 3 cm off the plan | 91.3 % | 87.3 % |
| The quickest policy: flew ten clean laps | 97.4 % | 96.7 % |
| The best three laps in a row of its middle drone | 8.62 s | 9.84 s |
| Ten clean laps with a weak motor and video that freezes | 90.8 % | 84.9 % |
| Ten clean laps with joints, pipes and gates 3 cm off the plan | 88.4 % | 80.4 % |
| The best a person has flown, with a real drone | 10.667 s | 12.467 s |

Where nothing is said about them, joints are 1 cm off. Off means typically, in each direction. Of its ten laps
each drone's quickest three in a row count, and the time in the table is that of the middle one of the drones
that finished. So it says how quick a drone is when it goes well, not how long any three laps take. The
person's time is a best as well. The stand-in for the joint detector still made the mistakes of one that had
only seen made-up rooms: a little fewer than now.

With an older filter the same training was tried with and without `--know-itself`. With it the middle drone's
three laps took 8.76 s and 9.96 s instead of 9.45 s and 10.96 s, but fewer drones flew ten clean laps: 90.9 %
and 83.2 % instead of 91.8 % and 91.2 %.

Looking ahead matters most. An early policy that didn't flew ten clean laps with only a third of its
drones, in 10.40 s and 13.70 s.

No real drone has flown any of this yet. With every picture drawn and the real detector, a policy
that finished with 77 % and 83 % by the stand-in was as fast, and finished with 46 and 53 of 64
drones. The ones in the table haven't been tried that way, and they aren't in `policies/`: `pipes.pt`
is an older one, which practised with the shorter delays of `REAL` and doesn't look ahead.

**Tracks it has never seen.** `--random 500` adds made-up tracks: rings and figures of eight with
four to eight gates, some with a loop over a gate or a box to dive into. With `--hard` they are closer
to what people race: tighter, with more gates, ladders and slaloms. A policy that practised on 2,000
hard ones flew ten clean laps by camera with 653 of 1,000 drones on 200 other hard tracks, and with
677 on plain ones. One that has only practised on Tracks 1 and 2 finishes no hard track at all. Both
were measured before the filter told joints apart as it does now.

## The training dashboard

One site in the browser, with three parts. A menu along the top of every page has a block for each, which says
what goes on there now and leads to it:

- **Training** shows every training: what is running and how far it is, what each run was told, how its
  pilot did, and how the learning works. That is what this section is about.
- **Flights** [plays any flight again](#watching-flights), in 3D.
- **Fly** is [the ground station](#the-ground-station), which flies the drone.

Going back to Training from another part opens the screen that was left.

```bash
uv run air65 dashboard                        # then open http://localhost:8780
uv run air65 dashboard --runs runs ../other/runs --port 8781
```

The page fills the window it is open in. In a large window a whole screen is in sight, and a list
that is longer than its panel scrolls inside it. In a smaller one the panels stand in two columns or
in one, and on a phone the names of the screens are a row under the menu.

**The boxes of all three parts can be made larger or smaller.** At a corner of a box the pointer turns
into the arrow for that: drag it, and the box gets wider or narrower and higher or lower at once. The
gap between two boxes can be dragged as well. The neighbours make room, and what a box has no room for
scrolls in it. A double click on the corner puts it back, and so does the button that shows after a
drag, for the whole screen. Each browser keeps its own sizes, for each width of window that has a
layout of its own. On Fly the buttons that stop and land the drone stay where they are, whatever is
dragged. In a window under 900 pixels across, or 1,000 on Flights, as on a phone, the boxes stand
under each other and can't be dragged.

### Keys

The site can be used without the mouse, with keys as in Vim. `?` lists those of the page that is open.

| Key | What it does |
| --- | --- |
| `j` `k`, `gg` `G` | Down and up, first and last: in the runs, the pilots and the flights, and elsewhere the page scrolls |
| `Ctrl-d` `Ctrl-u` | Half a page down and up |
| `5j`, `5G` | A number first: five down, and to the fifth. On Flights `5l` is five frames and `2L` two laps |
| `/`, then `n` `N` | Search the runs or the flights, then along what was found |
| `Enter` | Open the one that is marked. In Training `l` does too, and `h` goes back to all runs |
| `1` to `6` | The screens of Training, the views of Flights, the two tabs of Fly |
| `gt` `gf` `gy` | To Training, Flights and Fly |
| `f` | A label on everything that can be pressed. Typing the label presses it |
| `m` | A pointer, moved with `h` `j` `k` `l`, and quicker the longer they are held. `Enter` presses, `v` takes hold and lets go, as to turn a view, and `m` or `Esc` ends it |
| `:` | A command: the name of a part, of a screen or of a view, such as `:fly`, `:runs` or `:chase`, the number of a line, or `:help`. `Tab` fills it in |
| On Flights | `h` `l` a frame back and on, `H` `L` a lap, `0` `$` start and end, `,` `.` slower and faster, `o` the whole track |

**None of them flies the drone.** While the motors run they are all off, in Training too, but for `1` and
`2` on Fly: `L` lands and `Esc` stops, whatever is open. No label is put on what starts, lands or stops a
drone, and none has a letter that Fly uses. The pointer and the numbers are not on Fly, because `L` and
`Space` fly the drone there, and no command does. A digit alone opens a screen after 0.4 seconds, in
which a `j` may follow. A browser extension that takes keys itself, such as Vimium,
has to be switched off for the site, or `L` and `R` may never reach it.

There is room for a batch of fifty trainings and more. On Now each has a line, the ones in trouble
first, and a run is shown with the twelve of its sister runs that were told most like it. All of them
are in the table on Runs. A press on the name of a column puts the runs in the order of that column, and
a second press puts them back; the buttons show only those that are running, waiting, finished or cut
short; and the field finds the runs of which all the words typed into it are said. The address of the
page keeps what was asked for, so that a bookmark brings it back.

Over that table a clock says how long the simulated drones have flown in all, counted as if they flew
one after the other. Tens of thousands fly at once and faster than the clock, so an hour of training
comes to months of flying. The clock goes on while trainings run, and the table says the same of each
run.

The site is dark, and the browser extension Dark Reader is asked to leave it as it is. A page that is
left open starts anew by itself once there is a newer version of it, and shows what it showed before.
It waits with that while a drone is in the air.

The boxes at the top are the machine's numbers. There is more to each, under its box while the mouse
is on it, or once it is pressed: how it went through the last hour, the highest it was,
and why its box is yellow or red. For the graphics card that takes in its fans, its power, and how
many degrees are left before it slows itself down.

It shows the runs in `runs/`, or in the folders after `--runs`. A run is what a training leaves there
under one name, its log and the files it saves:

```bash
uv run air65 train-circuit --circuits track1 track2 --out runs/both.pt >> runs/both.log 2>&1
```

A training that is running is found by itself, wherever it writes, and its folder is shown as well. A
run that was copied from one of these folders into another is still one run, and is shown once.

**Trainings on other machines are on the same page.** What `air65 cluster fetch` brings back, in
`runs/machines`, is shown beside what runs here: each run says which machine it is on, how long its job
there may still go on, and why it waits or was ended, and Runs can show those of one machine only. They
are shown as they were when they were last fetched, and the page says how long ago that was. If no word
has come for longer than two fetches should take, a training is out of touch: whether it still runs
can't be told from here. The boxes at the top stay with this machine.

A training also keeps a journal beside its pilot, `runs/both.journal`: the commit of the code it was
started from, its command, and with every line it prints five numbers of the learning itself, which
its log doesn't hold. For a run that has one, Now and Compare draw those numbers too, Now checks two
more things for its health, and Runs says where the run came from. The Guide says what the five
numbers mean. A run from before there was a journal is shown as it always was.

| Screen | What it shows |
| --- | --- |
| Now | One run: its state, how far it is and when it will end, its curves with those of the runs most like it behind them, whether it is healthy, and what the machine is doing |
| Runs | Every run in a table, to search and to put in order, and how long all their drones have flown. Of the one that is chosen in it: its tests, where its drones crash, a replay, everything it was told, and its files |
| Pilots | The tested pilots side by side, each held against the pilot in the race window and the times to beat |
| Compare | Up to three runs: their curves on one chart, the settings they don't share, and whether the later ones did better than the first |
| Guide | For someone new to all this: the pilot's network with its real sizes, what one update does, what earns points, and the words the other screens use |

**It only reads.** Nothing is asked of a training and nothing is written into a folder of runs, so the
page can be opened and closed while trainings run. It never uses the graphics card: the card is asked
for its counters through `nvidia-smi` every five seconds, and nothing is computed on it.

**It listens on this machine only.** No other device can connect to it, and a page of another site,
open in the same browser, is told nothing. A phone can still use it where a program on the machine
hands the page on to one's own devices, as Tailscale Serve does, and the dashboard is told the names
they will use:

```bash
tailscale serve --bg --http=80 8780           # once: http://my-pc is then port 8780, in the tailnet only
uv run air65 dashboard --also-as my-pc my-pc.example.ts.net
```

Under such a name it shows everything, and starts nothing but practice in Fly: a replay is asked for
only on the machine itself. That also holds for a request that says it was handed on
(`X-Forwarded-For`), whatever name it came under.

**It can also stand on the internet**, so that no computer at home has to be on: see "On the internet".

**It flies a pilot again when asked.** A training's test says how many drones got round, not where the
others crashed. On the Runs screen a finished pilot can be flown again as its own test flew it: 400
drones for ten laps to find where they crash, or eight for a replay. That is done by `air65 fly-again`
on the processor, at low priority and one flight at a time. Beside a training it took five minutes to
find the crash places and three to make a replay. What it makes is kept in `~/.cache/air65-dashboard`,
or where `--kept` says, under the fingerprint of the pilot's file, so that each is made once.

**It holds a pilot only against one that was tested alike.** A training tests its pilot in the
conditions it trained it in: how late its video and sticks are, how well the angle of its camera is
known, and whether it flies by its camera at all. In harder conditions fewer drones get round, which
says nothing against the pilot. So the Pilots screen groups the pilots by how they were tested, and
where two runs were tested differently, Now and Compare say so, and in what, in place of better or
worse.

## Watching flights

The dashboard's page "Flights" plays any flight again, live and in 3D. Beside it stands what the drone
did, saw and believed at every moment: its laps, its tilt and sticks, the air to the nearest pipe, its
motors or how fast it turns, and the joints that were found, missed or made up in the network's picture.

**The list**, under "Flights" beside "Score", has every flight there is, the best score first, with a small
drawing of its track. The same drawings above the list choose the tracks: press one to see only that, and others to add
them. It can be searched, filtered by result, by pilot and to only the real flights or the simulated ones, and
put in order by score, time or date. It is read again whenever it is opened. On every track the flight with the
best score is marked "Best", and the newest "Newest". One that is both has both words. If only the real flights
are shown, they are the best and the newest of those, and it is the same with the simulated ones. The list shows
the logs in the folder `logs` beside each folder of runs, the runs that `air65 best-run` kept, and Betaflight's
blackbox files.

**The score** is out of 100, and the page shows what each part was given for. What a flight cannot
tell is not counted. A crash, also one while landing, is a failed flight, and so is one
that came down more than 50 cm from its spot. For the landing it counts
how far the drone came down from the spot where it stood, by its own reckoning, and how far it was
turned from how it faced there. A yellow X, painted on the floor, marks that spot. The logs of older flights don't
have it, and those were not flown back to it.

**A flight repeats** until it is paused. The slider sets the speed, from a tenth to four times. The
left and right arrow keys, and the two buttons "Frame", go exactly one picture of the drone's camera
back or on. With Shift they go a whole lap, and with Alt a single millisecond, as the buttons "ms" do.
While a key or a button is held they run on, and ever quicker. Things were written down only every 10 ms, so the page says whether the moment shown was
recorded or filled in between.
**Motors and movement** share a box, with the gates of the lap under both. A log has the sticks but not
the motors, so the simulator's drone is flown with the same sticks to work them out.

"As text" shows what the log says, in step. [Keys](#keys) do the same as the buttons.

**Six views**, on the picture's lower edge and on the keys 1 to 6, look from on board, from behind the
drone, from beside it, from above the track, from a fixed place beside the track, or from anywhere.
Drag to turn and turn the wheel to go nearer. The view stays when another flight is opened. "What the
network gets" shows what the drone's camera took last, with the joints that were found, missed or
made up.

**Every flight is shown in the same room**, whichever it was flown in, so an error that came from the
real room can't be seen in the backdrop. The page therefore names the room the flight was really in,
if the log says so. The room is one file, `backdrop.pt` in a folder of runs, one place out of a file
of [real rooms](#teaching-the-joint-detector-in-real-rooms); another file there shows another room.
It stays out of the repository, and without it the track stands on a bare floor.

**For a real flight** nobody knows where the drone truly was. It is drawn where it believed it was,
with how unsure it was of that, and the joints that were found are held against those that should have
been there from that place. If its video was kept beside the log, it plays in step with the rest. The
dashboard makes that ready the first time the flight is opened on its own machine.

**Blackbox files of Betaflight** play too. The drone's own flight controller can write down how fast
it turned and what its motors did, hundreds of times a second. Open such a file with the page's button
"Open a log" and then "A file of this device", drop it on the page, or copy it (`.bbl` or `.bfl`) into `logs`. The page plays each
flight in it beside the simulator: the same sticks, flown with the drone's own tune from the file. The
file doesn't know where the drone was. The path on the page is worked out from tilt and motors, and
drifts. `blackbox.py` is written after Betaflight's own writer and tested with files made the same
way, but it has not read a file of a real drone yet.

### A pilot's best run

```bash
uv run air65 best-run                         # the newest pilot on Track 1, then open the dashboard
uv run air65 best-run --pilot runs/swift1 --name swift1 --rooms runs/rooms/tested.pt
uv run air65 best-run --draw runs/best/swift1 --wide 1920 --hz 120    # draws a kept run again
```

A thousand drones fly ten laps each first, with a stand-in for the detector, and the quickest eight
that touched nothing fly again with every picture drawn and the real detector looking at it. The best
run is the one of those with ten clean laps and the quickest three in a row. So it is the best that the
pilot can do in the simulator, and not what it usually does: how many of the thousand got round is
kept with it.

With `--rooms` it flies in one of the real rooms, and else in a made-up one. A run is kept in
`runs/best`, which stays out of the repository: `run.json` has all its numbers, a hundred times a
second, `seen.npy` what the network got, and `run.mp4` a film. `--device cpu` does without a graphics
card, slowly: a run takes an hour or two.

## On a cluster

Many trainings at once need more graphics cards than one computer has. `air65 cluster` sends a batch
of them to a cluster, a set of machines that many people share, and brings back what they write. It
needs an account there, `ssh` and `rsync`, and that the cluster shares itself out with
[Slurm](https://slurm.schedmd.com), as most do. It has run with real Slurm on GitHub's machine, but on
no cluster with graphics cards yet.

**Once for each cluster**, say in `~/.ssh/config` how to log in. The last three lines keep a login open,
so that a password or a code is asked for once and not every minute:

```
Host cluster
    HostName login.cluster.example.ac.uk
    User your-account
    # ProxyJump your-account@gateway.example.ac.uk    if it can only be reached through another machine
    ControlMaster auto
    ControlPath ~/.ssh/%C
    ControlPersist 8h
```

Then copy `cluster.example.toml` to `my-cluster.toml`, which git ignores, and correct it with what
`about` prints:

```bash
uv run air65 cluster about my-cluster.toml
```

| To find out | For the line | Who says so |
| --- | --- | --- |
| Which queue has graphics cards, and how one is asked for | `partition`, `gres` | `about` |
| The longest a job may take there | `time` | `about` |
| Whether jobs have to name an account or a quality of service | `account`, `qos` | `about`, or its guide |
| How many jobs one person may run at once | `at_once` | its guide |
| Where large files go, how much fits, and when they are deleted | `folder` | its guide |
| Whether the login machine reaches the internet, for installing Python and torch | | its guide |
| The version of the cards' driver, if it is older than 580 | `torch` | the first job's log |

**A batch** is a file with a list of settings. Each run goes with each of the `seeds`, because one lucky
run says little. The options are those of the training program, and it checks them here, before
anything is sent:

```toml
program = "train-circuit"
seeds = [0, 1, 2]

[options]                       # what all of them share
circuits = ["track1", "track2"]
by-camera = true
carry-on = "runs/told.pt"       # is sent along

[[runs]]
name = "calm"
entropy = 0.003

[[runs]]
name = "bold"
entropy = 0.01
```

```bash
uv run air65 cluster send my-cluster.toml first-batch.toml --show    # what it would start
uv run air65 cluster send my-cluster.toml first-batch.toml
uv run air65 cluster fetch my-cluster.toml --every 60                # until Ctrl-C
uv run air65 cluster stop my-cluster.toml first-batch-calm-s0
```

`send` takes the code of the last commit, and refuses if there are changes that aren't in one, so that it
can always be told what a pilot was trained with. The first time, it also installs Python and torch in
the cluster's folder, about 6 GB, which needs no administrator. Then every training gets a job with a
graphics card of its own, `at_once` of them at a time.

**A training may take longer than a job.** Two minutes before a job's time is up its training is ended
and put in the queue again, and the next job goes on from what it had saved, which is at most a few
seconds old. If a cluster doesn't allow that, or something else ends a training, send the same batch
again: it starts whatever isn't through, not running and not waiting. A training that ended with an
error is not tried again by itself.

**What comes back** is in `runs/machines/NAME`: the same files as from a training here, and
`machine.json` with what the cluster says of each. Logs come every time, and pilots at the start and
once they stop changing, because they are large. Nothing is ever deleted, neither there nor here.

## On Modal

[Modal](https://modal.com) rents out graphics cards by the second, without a queue. `air65 modal` sends it
the same batches as `air65 cluster` sends a cluster. Short trainings have run there on five kinds of card.

```bash
uv run modal setup                                                    # once: logs in, in the browser
cp modal.example.toml my-modal.toml                                   # which card, and how much money
uv run air65 modal send my-modal.toml first-batch.toml --show         # what it would start and cost
uv run air65 modal send my-modal.toml first-batch.toml
uv run air65 modal fetch my-modal.toml --every 60                     # until all are through
uv run air65 modal stop my-modal.toml first-batch-calm-s0
```

`modal setup` keeps the login in `~/.modal.toml`, outside the repository. Nothing of it belongs in here.

**What it costs** is the card's time, and a little for processor and memory. The prices of 25 December
2026 are in `modal_site.py`. These were timed that day, with 100 updates of 32,768 drones on Tracks 1 and 2
by camera. The last two columns are worked out from that, with the start and the test at the end, which take 2 to 5 minutes together:

| Card | An hour | An update | 2,500 updates | They cost |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 | $3.50 | 0.74 s | 33 min | $1.95 |
| A100, 40 GB | $2.30 | 1.14 s | 52 min | $1.98 |
| A10 | $1.10 | 2.67 s | 115 min | $2.11 |
| H100 | $4.40 | 0.64 s | 30 min | $2.18 |
| L40S | $2.10 | 1.49 s | 65 min | $2.29 |

Two trainings at once on one A100 took 2.75 s an update each, so sharing a card costs more. Half the drones
take 0.71 s there and a quarter 0.38 s: less for an update, more for each drone. Another kind of training may
rank the cards differently, so try some:

```bash
uv run air65 modal compare my-modal.toml modal-trial.toml --cards A10 L40S A100-40GB --hours 0.3
uv run air65 modal fetch my-modal.toml --every 60
```

`fetch` says how long an update takes on each and what each training has cost, by the time it trained.
The bill is on Modal's own page, and is a little higher: a machine also costs while it starts.

**What keeps it from costing more:** a training is ended after `most_hours`, in all of its starts
together, and keeps what it has learned. Nothing is sent that could cost more than `most_dollars` if every
training took all of its hours. No card waits for work. An error is not tried again. These limits are
per batch, so also set a budget for the month on Modal's page Usage & Billing.

Modal may take a machine away at any time. It then starts the training anew on another, which goes on from
what was saved. What was ended goes on when its batch is sent again, with the code it began with and
`most_hours` more.

**To watch one**, leave `fetch --every 60` running: the dashboard shows it as running, a minute behind.
What comes back is in `runs/machines/modal`. Without this computer, the app's log on Modal's own page has
the lines that the training prints. A training goes on there whether or not anything here is on.

**A training can tell your site on the internet of itself**, every two minutes, so that it can be watched there
with this computer off. It gets a key of its own, which lets files into the site's folder for Modal and does
nothing else, and which Modal keeps as a secret:

```bash
ssh-keygen -t ed25519 -N "" -C modal -f ~/.ssh/air65-site-modal
uv run modal secret create air65-site AIR65_SITE_TO="air65-files@drone.example.com:" \
    AIR65_SITE_KEY="$(cat ~/.ssh/air65-site-modal)" AIR65_SITE_HOST="$(ssh-keyscan -t ed25519 drone.example.com)"
# on the server, with what is in ~/.ssh/air65-site-modal.pub:
sudo /opt/air65/hosting/key.sh runs/machines/modal "ssh-ed25519 AAAA..."
```

With `tells = "air65-site"` in `my-modal.toml`, whatever is sent from then on does it. A site that can't be
reached never holds a training up.

## Flight logs

```bash
uv run air65 seeing policies/seeing.pt --drones 24 --laps 3 --log logs --logged 2
uv run air65 debrief logs/A.jsonl                    # numbers and events
uv run air65 debrief logs/A.jsonl logs/B.jsonl       # two flights side by side
uv run air65 debrief logs/A.jsonl --page flight.html # a page that replays it
uv run air65 debrief logs/A.jsonl --again            # what today's filter makes of it
```

A log has a line for every picture (when it arrived, and the corners found in it), every radio frame
(where the drone thought it was, and the sticks it was sent), every change of its map, and every
event: gates, lost video, no gates in sight, crashes, landings. It is JSON, about 80 kB for each second of flight. A
separate thread writes it, so a slow disk can't hold up the flight, and a program that dies leaves
all but the last moments. `flightlog.py` lists what is in it. The pictures themselves are not kept.

### Logs of every new pilot, in folders and in Google Drive

```bash
uv run air65 logbook        # leave it running beside the dashboard
```

It looks every minute and does five things:

- When a training of a pilot that flies by camera is finished, the pilot flies each track it was tested
  on once more, from the floor to the landing. That takes about half a minute for each, on the
  processor. The first time, only the newest pilot does.
- A log whose flight is over is moved into a folder, such as `logs/Box/Passed/`, with its video and
  what else belongs to it. The page of flights, the ground station and `flown` find it there.
  `air65 logbook --put-back` undoes that. `air65 fit` and other programs that are given files need the longer way: `logs/*/*/*_real_*.jsonl`.
- Each log is copied to the same folders in Google Drive, under "Air65" and "Flight logs", with its
  video if it has one. A log is about 2 MB and a video 50 MB. The video of a real flight shows the room.
- Simulated flights are flown without drawing what the camera sees. When there is nothing else to do, it
  is drawn afterwards from the log, on the processor, for the best and the newest flight of each track.
  That takes about two minutes and 20 MB for each. What was drawn stays, also if another flight is the best one later. It is
  drawn in the one room of the page, so it needs `backdrop.pt`.
- What is new of the other files that git doesn't have is copied to Drive too: see "On another
  computer" below.

"Open a log" on the page of flights lists what is in Google Drive. A flight that is on this computer too
is played from here, and any other is brought here first. Without a network the copies wait, and all
the rest goes on. Nothing is deleted, here or there, and what somebody deletes in Drive isn't copied
again.

**To connect Google Drive**, once. Google wants every such program to be made known by whoever runs it:

1. Make a project in the [Google Cloud Console](https://console.cloud.google.com/projectcreate) and
   [switch on the Drive API](https://console.cloud.google.com/flows/enableapi?apiid=drive.googleapis.com)
   in it.
2. Under [Google Auth Platform](https://console.cloud.google.com/auth/overview), press "Get started". Any
   name will do, and the audience is "External".
3. Under [Audience](https://console.cloud.google.com/auth/audience), press "Publish app". Without that
   the sign-in ends after seven days. If it asks for a home page and a privacy policy first, give this
   repository's address for both, under "Branding".
4. Under [Clients](https://console.cloud.google.com/auth/clients/create), make one of the type "TVs and
   Limited Input devices", and download its JSON file.
5. `uv run air65 logbook --sign-in THAT_FILE` shows a code to type on Google's page, on any device.

What Google hands out is kept in `~/.config/air65/drive.json`, which only you can read.

**Privacy**: the program can see and change only the files that it put in your Drive itself. It sends
your flight logs and the files of your trainings to your own Drive and to nobody else, shares none of
them, and collects nothing.

### On another computer

The code is on GitHub, and what it made is in the folder "Air65" in Google Drive: the trainings with their
pilots, logs and saved states, the rooms, and the flight logs. So no computer is needed for good:

```bash
git clone https://github.com/benjaminrisbey/autonomous-drone && cd autonomous-drone && uv sync
uv run air65 logbook --sign-in THAT_FILE     # the file of the client, as above
uv run air65 store --fetch                   # everything but files over 50 MB
uv run air65 store --fetch 'runs/rooms/*'    # and those that are needed, by their names
uv run air65 dashboard                       # shows the trainings, and Drive's flights in "Open a log"
```

Programs work with the files on their own computer, since Drive is far too slow for a training.
`air65 store` alone says how much is here and in Drive, and `--send` copies what is new to Drive, which
the logbook does by itself while it runs. The state of a running training is sent every half an hour. If a file differs, the newer
one wins, and nothing is deleted. Drive keeps the older one for 30 days.

Left out are files that git has too and those that programs make again. Folders outside the repository
are kept as well if `~/.config/air65/places.toml` names them, such as `"real rooms" = "~/real-places"`. A
computer whose file doesn't name them gets them in `~/air65-files`.

### On the internet

The site can stand on a small server, so that it is there while the computers at home are off. It takes
about 0.1 GB of memory, because the computer at home works out all that takes long, and the server only
shows it: it has no torch. Whoever comes is asked for a password first. There is no Fly there: a drone,
simulated or real, is flown on the site of a computer at home.

The server needs Docker, and a program that speaks https and hands `drone.example.com` on to
`air65-site:8780` in the Docker network `sites`. With Caddy that is, on three lines:

```
drone.example.com {
	reverse_proxy air65-site:8780
}
```

```bash
# at home, where the logbook runs:
ssh-keygen -t ed25519 -N "" -f ~/.ssh/air65-site
# on the server, with what is in ~/.ssh/air65-site.pub:
sudo git clone --depth 1 https://github.com/benjaminrisbey/autonomous-drone /opt/air65
sudo /opt/air65/hosting/install.sh drone.example.com "ssh-ed25519 AAAA..."
sudo docker exec air65-site-1 python -m air65 door drone.example.com   # a link to choose the password with
# at home, in ~/.config/air65/site.toml:
#   to = "air65-files@drone.example.com:"
#   key = "~/.ssh/air65-site"
uv run air65 publish
```

From then on the logbook sends what is new every two minutes: trainings, pilots, replays, and flights with
their scores as the page shows them, but no videos, no rooms and nothing over 50 MB. What the camera saw
goes along for the best flight of each track and the newest. A flight that is gone here goes there too, and
nothing else is deleted there. `air65 publish --list` names it all. With them goes which trainings run and
how that computer is doing, so the site shows the time left, the health checks and the machine's numbers as
the site at home does. It calls the computer "Desktop", or what `name` in `site.toml` says. Once nothing has
come for six minutes, it says so and counts nothing on. The key only lets files into one folder, so whoever
breaks into the server finds copies there and no way back. Another computer that sends its trainings itself
gets a key of its own, which only lets files into one folder and deletes nothing:
`sudo /opt/air65/hosting/key.sh runs/machines/NAME "ssh-ed25519 AAAA..."`.

The server looks every ten minutes for a newer commit of `main` whose checks have passed on GitHub, and shows
that from then on. If it doesn't come up, the one before is put back. A forgotten password is replaced with
a new link from `air65 door`, which works once and for a day.

### What a debrief tells

The debrief also flies the simulated drone from many moments of the flight on the sticks that were
sent, for 0.3 s each, and says where it ends up compared with the log. In tests on the simulator it told
drones with 12 % more thrust, and with more drag, from typical ones. Motors twice as slow barely
showed.

To watch a flight again, beside another one:

```bash
uv run --group live air65 flown                            # the newest real flight in logs/
uv run --group live air65 flown logs/real.jsonl logs/simulated.jsonl
```

Without names it takes the newest real flight, or the newest flight if none is real, and looks for
one of another kind round the same gates to put beside it. (`air65 remote --simulate --log logs`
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
uv run air65 remote policies/seeing.pt --simulate --laps 3 --log logs   # no hardware needed
uv run air65 remote runs/mine.pt --circuit track1 --simulate --tune air65-ii-racing --camera-deg 35
cp real.example.toml my-drone.toml                                                # then fill it in
uv run air65 remote --setup my-drone.toml --video-only                  # look, don't fly
uv run air65 remote --setup my-drone.toml --log logs                    # take off, hover, land
uv run air65 fit logs/*_real_*.jsonl --setup my-drone.toml --delay      # how late it obeys
uv run air65 remote --setup my-drone.toml --log logs --laps 1           # a slow lap
uv run air65 remote policies/pipes.pt --circuit track1 --setup my-drone.toml --log logs
```

Fly them in that order. Add `--circuit track1` to each once the pipes are up. Before that, the setup file
can say where two or more home-made gates stand: the drone finds its place by what its camera sees, so it
can't even hover in a room with neither.

Build the pipes as exactly as you can, measure how far some joints are from the plan, and say so in the
setup file, as `joint_off_m`. A few centimetres are no longer the end of a race, as the filter works out in
flight where each joint really stands, and the pilot goes by that. In the simulator 95 of 100 racing drones
landed after three laps of Track 1, and 97 after three of Track 2, with every joint typically 3 cm off in
each direction and the pipes and gates with them. With 1 cm it was 98 and 99. On Track 1 as many landed if
the program took them to be 1 cm off when it was 3.

After a flight among pipes that landed, a file beside its log, `..._drone0.joints.toml`, says where it found
the joints. Name it in the setup file as `measured`, as below, and the next flight starts from there.

The camera can also measure them before the first flight. Take the propellers off, put the drone on the
floor, start the recording, and carry the drone once round the track. Walk slowly, a metre or so outside the
pipes, with the camera towards them:

```bash
uv run air65 footage --setup my-drone.toml --log logs
uv run air65 measuring logs/2026-..._by-hand.jsonl --setup my-drone.toml --circuit track1
```

`measuring.py` works out together where the camera was and where the joints are, and writes a small file. Name
it in the setup file, as `measured`, and pilots go by it instead of the plan. Pictures can't tell how large
everything is, so cut the pipes to length. It was tried on six simulated laps with drawn pictures, each
25 s round a track whose joints were typically 2.3 to 3.3 cm off the plan in each direction. In four of them
they came out within 0.3 to 0.4 cm, and the worst joint 1.2 cm off. The other two it now refuses, because it
was clear where the camera was in fewer than half of the pictures. From one of those the joints would have
come out up to 14 cm wrong. By the joints as those four laps measured them, 291 and 290 of 300 simulated
drones landed after three slow laps of Tracks 1 and 2, and of the steadiest racing pilot's, 294 and 297 of
300 finished ten laps. That was before the filter worked out the joints itself. No real video was tried yet.

`remote.py` flies anything that gives pictures and takes sticks. There are two such things:

- **The real one.** `receiver.py` has ffmpeg read any capture device it knows, on Linux or Windows, and
  takes interlaced frames apart into single fields. `radio.py` sends the sticks 250 times a second to an
  ExpressLRS module on a serial port, in its own language, CRSF, and reads the drone's telemetry.
- **A stand-in** (`stand_in.py`), which is a simulated drone with everything in between: late pictures,
  sticks rounded to CRSF's steps, Betaflight's rules for arming, and BETAFPV's own tune. With `--draw`
  it draws each picture for the detector to look at. `--tune` and `--camera-deg` make it another drone.

One drone flies on the processor, where it takes 2.4 to 4 ms for each 10 ms of flight, of which 2 to 2.4 are the
pilot's. A graphics card is about 20 times slower at this, and only worth it for the detector, which
takes 11 to 33 ms a picture without one. It starts with some seconds of compiling, which needs g++.
In those seconds the careful pilot also plans its line, and just before the motors start Python tidies
its memory. In the middle of a flight either would hold the sticks up for 0.1 to 0.2 s, and the pilot
may fall no more than 0.08 s behind.

The motors don't start with less than 20 pictures a second. They stop, and don't start again, when

- the pilot program hangs, crashes or is killed. Another process does the sending, and it notices within
  0.1 s. Without it the radio module would repeat the last sticks for a second.
- the video stops for 0.3 s, or for 0.5 s shows something other than what the pilot expects, as after a
  crash; or a racing pilot gets through no gate for 2 s, as when the drone hangs in a pipe and sees just
  what it expects there. In 77 crashes of the stand-in among pipes the motors stopped after 1.1 s
  typically, and 4.2 s at worst.
- the drone goes quiet, says it has switched its motors off, or is tilted very differently from what
  the pilot believes; or its battery is empty.
- the pilot believes it is outside the room, falls behind, or has flown for two minutes.
- it still stands on the floor after 2 s, because its pictures don't agree with where it was put down. It
  takes off once 20 things in them were where they should be, and 70 % of all it saw, less those that its
  detector usually makes up. It waits up to a second for a picture of four things or more, to place itself
  by.
- someone presses Enter.

**Stopping means that it drops.** For the first runs take the propellers off, and later put a net or a
mattress under it.

The pilot has to know the drone. A policy that learned to race an Air65 II Racing by camera, with the camera
at 35°, flew the stand-in three laps round `track1` and `track2`, 40 times each:

| The drone, and what the pilot was told | Flew every gate and landed |
|---|---|
| The one it learned on | 80 of 80 |
| BETAFPV's other tune and the camera at 32°, and told so | 78 |
| Its camera 1° lower than told | 76 |
| 2° lower, 2° higher | 66, 68 |
| Told BETAFPV's other tune | 74 |
| Told the simulator's tune, which is much softer | 44 |
| Video 60 ms late, or 80 ms, and the sticks 10 or 20 ms later than usual | 73, 66 |

The stand-in's pipe joints stand exactly on the plan. Those of real pipes don't, so expect fewer.

What is still missing or unknown:

- How late the drone really obeys. A first hover tells (see below); the policies learned with a video at
  most 50 ms late.
- The lens, which needs a calibration, and whether the detector finds anything in real video. It has
  only seen drawn pictures.
- The serial speed. ExpressLRS 3 modules want CRSF on their own pins, and take it over USB only from
  version 4, or with the pins reassigned.
- The mode switches are as BETAFPV sets them. Compare them with the Modes tab in Betaflight first.
- WSL doesn't see USB devices by itself. Running it on Windows itself should work, but hasn't been tried.

### The first flights

Without a policy, `careful.py` flies. It knows the course and nothing was learned, so there is less that
can surprise it. It stands and looks first, to find out to a centimetre or two where it was put down
(`standing.py`): it puts its first twelve pictures together and searches the whole floor for the one place
and direction that they fit. If there is none, or two fit about as well, it stays down. Then it rises to the line's height, hovers, and flies its laps at up to 1.3 m/s, on the
racing line moved to at least 0.3 m from every pipe, facing wherever it sees most joints rather than
where it goes.

**A flight round pipes ends where it began.** After the last lap the drone flies back to the spot where it
stood, turns the way it faced there, and sinks. So one flight can be compared with the next, and a
simulated one with a real one. The mark to put it on is `[start]` in the setup file, or `start` in
`circuits.json` without one. If a drone with a policy finds itself more than 15 cm or 15° off the mark, it
lands where it really stood, unless a pipe is above that, and its log says so.

After a race `careful.py` takes over from the policy for that. It brakes right after the last lap, turns
round and flies straight back, at the height of the line and bent round pipes that are near. Only `track3`
flies 1.7 m on first: braking at once there, 95 % landed. Lap times end at the first gate as before.
Where it slows down (`slow_from_m`) and leaves the line (`leave_at_m`) was found for each track by flights.
Some places that look as good are not: it needs three joints in view, and room to turn beside the next
gate. A race can also end 0.2 m above the floor and on the way down, so it first stops sinking and brakes
hard a fifth of a second later. Flying up and back over the pipes was worse, because a camera that is
tilted up sees no joints from there. Without a policy it flies on round the lap and lands on the mark.

Of 950 to 985 simulated drones a track that had flown three laps, with joints 1 cm off, weak motors and a
video that freezes now and then, so many landed. The three small tracks had a policy that flies 3 m/s:

| | `track1` | `track2` | `track3` | `track4` | `track5` | `box` | `orbit` | `clover` |
|---|---|---|---|---|---|---|---|---|
| Straight back | 99.1 % | 100 % | 99.8 % | 99.9 % | 100 % | 99.6 % | 99.6 % | 99.7 % |
| Seconds from the last lap to the floor | 6.0 | 5.7 | 6.8 | 4.5 | 5.7 | 5.7 | 7.0 | 5.7 |
| Round the lap | 99.1 % | 100 % | 98.8 % | 99.3 % | 99.3 % | 99.8 % | 97.8 % | 99.7 % |
| Seconds from the last lap to the floor | 10.7 | 8.6 | 10.6 | 10.4 | 11.3 | 5.0 | 6.5 | 6.5 |

They stood 1 to 2 cm from the start, typically, and 19 of 20 within 3 cm, or 5 cm on the small tracks. A
real drone, with a worse camera, will be further off. Asked to land at once, as with `L` at the ground
station, it doesn't fly back, but lands where nothing is under it and it sees three joints or more all the
way down.

The ground station's stand-in was also put down beside the mark, with the pilot told only where the mark
is: 50 flights a row, ten on each of the five tracks, without the few that would have stood in a pipe.

| Put down | Landed | Stayed down, unsure | Lost or crashed |
|---|---|---|---|
| on the mark | 50 | 0 | 0 |
| 10 cm off | 50 | 0 | 0 |
| 25 cm off | 33 | 9 | 8 |
| 25 cm off, turned by 20° | 31 | 11 | 8 |
| 50 cm off | 23 of 48 | 11 | 14 |
| 1 m off | 20 of 49 | 15 | 14 |
| turned by 45° | 29 | 21 | 0 |
| turned by 90° | 16 | 32 | 2 |

None of the 397 took off while more than 15 cm or 10° wrong about where they were: those that got lost knew
it, but the policy had never started from there. On `box`, `orbit` and `clover` one corner looks like the
next. There all 60 on the mark or 10 cm off landed, 106 of the 120 that stood 25 cm or more off stayed down,
and 2 of those, 50 cm off, took off wrong. So a real drone belongs within about 10 cm of its mark.

It steers by where the drone will be once the sticks already on their way have taken effect
(`foresee.py`). Without that, a video 60 ms late made it swing into the pipes.

`rehearsal.py` flies whole flights like that, from the floor and back, with many simulated drones that
all differ a little. With an Air65 II Racing's settings:

| 80 drones, one slow lap and land | Joints 1 cm off the plan | Late video and sticks too | Joints 3 cm off |
|---|---|---|---|
| `box` | 79 | 79 | 78 |
| `orbit` | 80 | 80 | 78 |
| `clover` | 80 | 80 | 78 |
| `track1` | 80 | 80 | 75 |
| `track2` | 80 | 80 | 78 |
| `track3` | 78 | 78 | 79 |
| `track4` | 79 | 77 | 78 |
| `track5` | 80 | 80 | 80 |

Off means typically, in each direction, and the pipes and gates are off with their joints. The camera is at
35°. Late is a video 50 to 70 ms old and sticks that take 10 to 30 ms.

**The tracks to start with** are `orbit`, `box` and `clover`, which need no trained pilot. All are flown with one box:
a cube of 12 pipes and 8 corner joints that stands on the floor in the middle of the room. The orbit goes
round it at 1.2 m from its middle and 55 cm above the floor, with the camera towards it. The box track goes
through it and back round the outside. The clover goes through it four times a lap, once from each side, with
a loop round a corner in between. After a hover, the orbit is the easier first lap, as it never comes
nearer to a pipe than 70 cm:

```bash
uv run air65 remote --setup my-drone.toml --log logs --circuit orbit --laps 0   # hover beside the box
uv run air65 remote --setup my-drone.toml --log logs --circuit orbit --laps 1
uv run air65 remote --setup my-drone.toml --log logs --circuit box --laps 1
uv run air65 remote --setup my-drone.toml --log logs --circuit clover --laps 1
```

The setup file's `[start]` says where the drone stands, and each track needs its own. Leave `[start]` out and it
is taken to stand on the spot where the track begins, which `circuits.json` has as `start`. Put it down there
each time, as it also lands there. For the first three, seen from the middle of the box, with the room's length
as north, and for the others from the middle of their plan:

| | North | East | Heading |
|---|---|---|---|
| `orbit` | -1.06 m | 0.61 m | -30°, towards the box |
| `box` | -0.98 m | 0.00 m | 0°, towards the box |
| `clover` | -0.98 m | -0.24 m | 20°, towards the box |
| `track1` | 0.30 m | 0.91 m | -48° |
| `track2` | 0.30 m | 0.30 m | -125° |
| `track3` | 0.30 m | 1.37 m | -105° |
| `track4` | -0.30 m | 1.52 m | -43° |
| `track5` | 0.91 m | 0.15 m | -68° |

`train-circuit` only practises on them if it is told to.

`remote.py` does the same with the real drone's settings before each flight, and doesn't start the motors
if fewer than 80 % land.

### What flights tell about the drone

The pilot has to know how long it takes from sending the sticks to seeing in the video what they did. In
the simulator, a pilot that knew this to 10 ms got round far more often than one that took it for the
usual. `fit.py` works it out from the log of a hover, with `--delay`, and prints a line for the setup file:

```bash
uv run air65 fit logs/*_real_*.jsonl --setup my-drone.toml --delay
```

Without `--delay` it also looks for the drone's thrust, drag, battery and motor lag, and for how the lens
looks at the world. It wants a lap for that, and takes some minutes. It shows many copies of the filter the
same pictures and sticks, each copy with slightly other numbers, and those win that best foresaw where
things would be in the next picture. What it isn't sure of, it leaves out.

The next rehearsal then flies that very drone, and so does `train_circuit.py --tune my-drone.toml`.

Tried on simulated drones whose numbers are known, but which `fit.py` wasn't told:

| Flight | What it found |
|---|---|
| A hover of 5 s, five drones | The delay, 0 to 3 ms off. Without having swayed on purpose: that didn't help |
| Three fast laps, three drones, or one slow lap, two | The delay, 0 to 1 ms off, thrust 1 to 8 % and the camera's angle 0 to 1° |

A sixth drone matched the wrong joints as it took off, lost its way and was no use. In a slow lap there is
little wind, so it says nothing on drag, and a fast one not much. Only how strong a drone is for its weight
can be seen, so weigh it, and put `mass_kg` under `[drone]`. **None of this has seen a real flight yet.**

### The video is kept

With `--log`, a flight's video lands next to its log, as an `.mkv` that any player opens. It has the
320 by 240 pictures the detector looked at, nearly as sharp as they came, about 40 kB each, so 150 MB a
minute. The log says when each picture was taken. An ffmpeg process does the encoding. If it falls behind,
pictures are left out of the video and the log says how many, but the drone's sticks never wait for it.

`uv run air65 footage --setup my-drone.toml --log logs` records a flight that you fly by hand.

### Teaching the joint detector in real rooms

A made-up room has patterns, posters, boxes and lamps, but no lampshades, tools or window frames. So pipes can
also be drawn into photos of real rooms:

```bash
uv run air65 rooms                                                          # fetches 900 MB into runs/rooms
uv run air65 train-joints --carry-on policies/joints.pt --rooms runs/rooms  # needs the graphics card
uv run air65 train-circuit --test policies/any-pipes.pt --draw --rooms runs/rooms/tested.pt
```

The photos are 140 of [Poly Haven](https://polyhaven.com/hdris/indoor)'s, which are free for any use (CC0):
homes, offices, workshops, halls, museums, empty buildings and studios. They show everything round one spot, and
how bright it was, so the pipes get the light that was in the room. Half of the pictures in training are then
taken in 112 of these rooms, and the other half in made-up ones. The other 28 are only for testing. The last
line flies simulated drones by camera in those.

A photo doesn't say how far away anything is, so each room is taken for a box with the floor 1.5 m below the
camera, and pipes are never behind the furniture. That is why the detector was also tested in 20 spots of five
buildings that were measured with depth cameras or a laser: 16 from
[ToF-360](https://huggingface.co/datasets/COLE-Ricoh/ToF-360) (Ricoh and DFKI, CC BY-NC-SA 4.0) and 4 from
Indoor3Dmapping (Gexcel and CRS4, CC BY 4.0). Nothing learns from those, and `air65 rooms` doesn't fetch them.

`joints.pt` was taught like this for 40 minutes, going on from `joints-made-up.pt`, which had only seen made-up
rooms. Both looked at the same 2,048 new pictures of each kind, with a usual radio link:

| Rooms | Detector | Joints found | False finds in a picture | Of those, away from any joint |
|---|---|---|---|---|
| Real, from photos | `joints-made-up.pt` | 58 % | 1.9 | 1.4 |
| | `joints.pt` | 70 % | 0.9 | 0.4 |
| Real, measured | `joints-made-up.pt` | 50 % | 2.0 | 1.6 |
| | `joints.pt` | 59 % | 0.7 | 0.4 |
| Made-up | `joints-made-up.pt` | 71 % | 0.9 | 0.3 |
| | `joints.pt` | 77 % | 0.9 | 0.3 |

False finds away from any joint matter most, because they can put the drone in the wrong place. In real rooms
they were mostly small dark spots, lamps, and the corners of things on the ceiling. Some of what it gained in
made-up rooms may only be from the longer training.

Then `policies/any-pipes.pt` flew three laps by camera with each detector, every picture drawn, with 128 drones on
Track 1 and 128 on Track 2. So many flew them without touching anything:

| Rooms | `joints-made-up.pt` | `joints.pt` |
|---|---|---|
| Real, from photos | 106 of 256 | 174 of 256 |
| Made-up | 179 of 256 | 183 of 256 |

### Teaching the detector with real video

Both detectors have only ever seen drawn pictures. They can learn from a real video as well, and nobody has
to mark thousands of joints by hand:

```bash
uv run air65 footage --setup my-drone.toml --log logs                       # fly slowly by hand
uv run air65 marking logs/*_by-hand.jsonl --setup my-drone.toml --circuit track1
uv run air65 train-joints --carry-on policies/joints.pt --real labels/*.pt  # needs the graphics card
```

The recording should begin with the drone on the floor. `marking.py` lets the detector look at every picture,
and works out where the camera was all along the flight from what it found. It uses what came after a picture
as well as what came before, which the pilot can't. That says where every joint is in each picture, also where
the detector missed it. It keeps ten pictures a second and marks a joint only if its place is known to a pixel
and the detector found it there, or found it shortly before and after. The rest is left open.

It writes a page, too. Look through it, click the pictures that are wrong, and it gives the command that leaves
them out. The last fifth of each video is never learned from, and `--test` with `--real` shows how well a
detector does on that.

Tried on drawn video of simulated flights, where the truth is known, with furniture that wasn't on the plan:

| Flight | Pictures whose place it knew | Marks off by, typically and 95 in 100 | Joints added that the detector had missed |
|---|---|---|---|
| Two slow laps | 85 and 73 % | 0.5 and 1.6 px | 178 and 180, to 916 and 801 found |
| Two fast laps | 19 and 17 % | 0.5 and 1.5 px | 19 and 8, to 114 and 121 found |

So fly slowly. Whether it helps was tried with the two slow laps, washed out, greenish and blurred so that they
looked like nothing the detector knew. It trained for 4 minutes, and was tested on the last fifth of each:

| Joints found | In that video | In drawn pictures |
|---|---|---|
| `joints-made-up.pt` as it is | 45.7 % | 63.6 % |
| After 4 minutes without the video | 43.9 % | 63.0 % |
| After 4 minutes with it | 84.5 % | 61.7 % |

That is the same flight in the same room, so it says that the detector gets used to a camera, not how well it
does in another room. For a track with home-made gates, leave out `--circuit` and use `train_detector`. It also prints
what it found out about the lens, except for the camera's tilt, which a video alone can't tell. **It hasn't seen
a real video yet**, and whether the detector finds enough in one to begin with is the open question.

### Video from a Wi-Fi adapter

An RTL8812BU Wi-Fi adapter can receive the drone's analog video, with
[fpv-snowcatcher](https://github.com/Astro-Pete/fpv-snowcatcher). WSL can't see such an adapter, so that part runs
on Windows and hands its pictures to this program in WSL. `video-sender/` is that part: a small program around
fpv-snowcatcher's receiver, without a window. In the setup file:

```toml
[video]
input = "tcp://0.0.0.0:5599?listen=1"   # waits for video-sender
options = ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "320x240", "-framerate", "60"]
frames_hz = 60.0
fields = ""       # each field comes as a picture of its own
late_s = 0.03     # measure it
```

GitHub builds the Windows program: open the newest run of
[Video sender](https://github.com/benjaminrisbey/autonomous-drone/actions/workflows/video-sender.yml) and download
`video-sender-windows`. The adapter needs another driver first, as fpv-snowcatcher's user guide explains, and is no
Wi-Fi adapter as long as it has that. Then, in PowerShell:

```powershell
$wsl = (wsl hostname -I).Trim().Split(' ')[0]   # another one after every restart of WSL
.\video-sender.exe --test --to "${wsl}:5599"    # without the adapter: a made-up radio signal
.\video-sender.exe R1 --to "${wsl}:5599"        # the drone, on channel R1. Enter stops it
```

It can be started before or after the program in WSL, and connects again by itself. If there is no room on the
connection, it leaves pictures out rather than send old ones. **Don't send to `localhost`:** Windows then holds
the end of each picture back until the next one comes.

The made-up picture has a clock in it. While `video-sender --test` runs, this tells how late the pictures are:

```bash
uv run air65 clock-in-video --setup my-drone.toml
```

| Measured on 2026-12-23, without an adapter, on a computer with little else to do | |
|---|---|
| Decoding, sending and ffmpeg, all in WSL | 1.7 ms, 5 to 7 ms at worst |
| From Windows to WSL's own address | 0.2 ms, 0.9 ms at worst |
| From Windows to `localhost` | 17 ms |

A picture is only complete 8 ms after its middle line, which comes on top, as do the camera, the transmitter and
the adapter. While the same computer ran tests and trained, single pictures came up to 80 ms late, so do neither
during a flight. **It hasn't received a real drone yet.** To build it yourself, with Rust:
`cargo build --release` in `video-sender/`.

Any other program can send pictures in the same way: 320 x 240 x 3 bytes of red, green and blue each, with
nothing in between.

### Turn rates for the computer

The policies learned with the first Air65's turn rates. The Air65 II Racing [comes with
others](https://whooptool.com/samples/air65ii-racing), and in the simulator the pipe pilot can't fly with
those. So the drone gets a rate profile that only the computer uses, and by hand it flies as it always did.

1. In Betaflight's command line, type `diff all` and save what it prints as `my-drone.txt`. That is also
   the way back.
2. `uv run air65 rates my-drone.txt` prints the lines to paste there. It refuses if the drone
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
uv run air65 preflight my-drone.txt --policy policies/pipes.pt --circuit track1
```

This first reads the settings and lists what is in the way: another Betaflight than 4.5, an arm switch that
isn't on AUX1, a mode that levels the drone by itself, no turn rates for the computer, telemetry that is off,
and so on. Then 60 simulated drones with those settings, that camera angle and that video delay fly the laps,
and at least 48 of them have to finish. That takes 10 to 30 seconds on the processor. `remote.py` does both
before it asks to start the motors, and won't fly if either fails. It can only know the settings in the file,
so save a new one after every change to the drone.

Training can use the same file: `air65 train-circuit --tune my-drone.txt --camera-deg 35`.

### The ground station

```bash
uv run --group real air65 dashboard           # then open http://localhost:8780 and choose Fly
```

Start it on the computer that the radio module and the video receiver are plugged into, in the folder
with `my-drone.toml`. Fly then has a button that connects the drone, and one to practise with a
simulated drone, which needs no hardware. It is `remote.py` with a page in front of it: the same pilot, the same limits, the same rehearsal and the same flight logs. **Like the
rest of this section, it has only ever flown the stand-in**, and met a real video and a real serial
line only as a recording and a pretend module.

What it adds is the time on the ground. It can be started before anything is plugged in:

- The setup file, the drone's settings, the video and the radio are each looked at ten times a second
  and opened again by themselves. The camera can be watched with no radio connected, and a file that
  is saved or a cable that is plugged in is noticed without a restart.
- **Before take-off** lists what a flight needs, in the order to see to it: the setup file, the
  drone's settings (what `air65 preflight` says), the video, the track in view, the radio module, a
  drone that answers in acro mode with its motors off, the battery, the rehearsal, and your word that
  nobody is near (`R`). Whatever is missing says what to do about it.
- **Next flight**, at the top, is a hover, slow laps or a race, in the order the first flights should
  go. Hold `Space` for a second to start. `Esc` stops the motors at any time, also while they are
  being started. `L` lands. `Enter` clears a flight that is over.
- After a flight, **Why it ended** says what stopped it and what to look at, with the last two
  seconds in numbers: pictures a second, the longest wait for one, how much of what it saw fitted its
  map, where it believed it was, the battery. After a hover it works out how late the drone obeys, as
  `air65 fit --delay` does, and can write that into the setup file (the file as it was is kept).
  That takes some minutes. It and the rehearsals run in processes of their own, so the next flight
  needn't wait for them and isn't held up by them.
- While it flies, the video says how late the sticks left at worst and how many pictures were dropped
  or came too late to use.
- **Copy report** puts all of that into the clipboard as text, with the list before take-off and
  what happened. The same lines are kept in `station.log` beside the flight logs.
- **The large picture** shows what the drone's camera sees, or the track from above and from the side:
  two tabs, on the keys `1` and `2`. Every flight begins with the camera. The gates are under it on both.
- **Past flights** reads the log folder: how each flight ended and why, its laps, and speed, position error
  and battery over the whole flight.
- **Flight settings** has the pilot for a race, the limits, what the setup file says of this drone, the
  keys, and the button that closes the ground station.

The ground station is a program of its own, so nothing of the dashboard is between `Esc` and the motors,
and a flight goes on if the dashboard ends. It can also be started without the button, and the page
finds it:

```bash
uv run --group real air65 station                    # the drone that my-drone.toml describes
uv run air65 station --simulate                      # a stand-in, with no hardware at all
uv run air65 station --simulate --setup my-drone.toml   # a stand-in of that very drone and room
```

Round pipes, a race is flown by the newest pilot in `runs/latest/`, on the tracks it has practised, and
otherwise by `policies/pipes.pt`. The flight settings can choose another.

Training can be looked at during a flight. The block of Fly in the menu then says how the
flight goes and has the buttons to land and to stop it, and `L` and `Esc` work too. Flights is another page, which would leave the drone alone,
so the menu doesn't open it while the motors run. Another device that may look at the dashboard, such
as a phone, can watch every flight.

It can also practise. On the simulated drone it has every button that the computer itself has, and a
flight there bears six seconds without a connection. A simulated drone that nobody has looked at for a
quarter of an hour is closed. **The real drone takes no order from another device**, not even to stop:
all that is passed on is marked as coming from one, and the station itself refuses it.

Three things to know before trusting it with a real drone:

- A browser only hears keys while its window is in front. Keep it in front during a flight. If another
  window comes in front while the motors run, the page says in red that `Esc` and `L` don't reach it.
- If the page that started the flight is closed, left for another page or stops asking for 1.5 s,
  the flight ends as if `Esc` had been pressed. If the program itself dies, the radio process stops the
  motors, as above.
- Only this site's own page can start a flight, and only when the computer is asked as
  `localhost`. Any other web page that tries is refused; it could stop the motors and nothing more.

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
