# autonomous-drone

A small racing drone, a BETAFPV Air65, that flies itself round a track of plastic pipes. A computer
watches the drone's video, works out where it is and sends stick commands back. The idea follows
Saqoosha's [tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw).

The simulator comes first. A policy learns to fly in it, on thousands of drones at once, before
anything runs on the real drone.

| Stage | What | Status |
| --- | --- | --- |
| 1 | One simulated drone, checked against the C++ simulator in `drone-project` | done |
| 2 | Thousands at once on the GPU, with the speed measured | done |
| 3 | Tracks of pipes: gates, laps and crashes | done |
| 4 | Trained policies, with delays and a different drone every time | done |
| 5 | Simulated camera and the detector of pipe joints | done |
| 6 | Position from the detected joints, and ten laps by camera | done |
| 7 | Everything a real drone needs, tried with a stand-in | done |
| 8 | A real drone | not yet |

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

`uv run ty check` checks the types, as `pyproject.toml` tells it to.

GitHub checks every push to `main` and every pull request: the formatting, `ruff`, the order of the
folders, the types, and the tests, which are shared out over three machines. They have no graphics
card, no `drone-project` and no built `video-sender`, so they skip the tests that need one of them.
For any other branch the checks are started by hand: `gh workflow run checks.yml --ref BRANCH`.

The programs run from this checkout, started at its top. The trained pilots are in `policies/`,
beside the code and not inside the package, so a wheel built from here would have the code and no
pilots. `runs/`, `logs/` and `labels/` are looked for where a program is started.

Everything is watched on [one site in the browser](#the-training-dashboard): the trainings, any flight in 3D,
and the real drone. Start it with `uv run air65 dashboard`.

## What's here

The code is in `src/air65`, in thirteen folders. They are in an order, and each uses only the ones
before it, which `uv run lint-imports` checks. Every program is started as `uv run air65 <name>`, and
`uv run air65` lists them all.

| Folder | What |
| --- | --- |
| `physics/` | The drone itself: its numbers, its flight controller, and the simulator, slow and fast |
| `tracks/` | The room, the circuits of pipes, and the rules of a race round them |
| `vision/` | What the drone's camera sees: drawing it, what the radio does to it, and finding joints in it |
| `hardware/` | A real drone's side: its radio, its video and its settings |
| `pilots/` | What flies a drone: the learned pilot, and what real life does to it |
| `navigation/` | Flying by camera: where the drone is, where the joints are, and the pilot for first flights |
| `records/` | What is kept of a flight, its log and its video, and what they tell afterwards |
| `trials/` | Trying trained pilots out: on known and unseen tracks, by camera, and on a page |
| `training/` | Teaching policies and detectors, and marking real video for a detector to learn from |
| `flight/` | Flying one drone from the computer, real or simulated, and what is checked before |
| `clusters/` | Sending trainings to a cluster of other machines or to Modal, and bringing back what they write |
| `dashboard/` | The site in the browser: every training, the flights to play back, and the ground station's page |
| `station/` | The ground station: what flies a drone for the site's page Fly |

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
| `room.py` | The room that a track stands in |
| `layouts.py`, `circuits.json` | The known tracks, by name |
| `circuit.py` | Tracks built from pipes: where the pipes, gates and joints are |
| `random_circuits.py` | Made-up ones |
| `circuit_race.py` | The rules: gate passes, lap times, crashes and restarts |
| `ground.py` | Puts drones on the floor where a real one would stand |

| In `vision/` | What |
| --- | --- |
| `camera.py` | The lens, and where things appear in the picture |
| `render.py` | Draws what the camera sees, in made-up rooms |
| `real_rooms.py` | Real rooms instead, from 360-degree photos |
| `pipework.py` | What it sees of pipes and their joints |
| `video.py` | What the camera and the analog radio do to it |
| `detector.py` | The network that finds the joints |

| In `hardware/` | What |
| --- | --- |
| `crsf.py`, `betaflight.py` | The radio's language, and how the flight controller takes sticks and switches |
| `receiver.py`, `radio.py` | Video in from a real drone, and sticks out to it |
| `clock_in_video.py` | How late that video is, with the test picture of `video-sender/` |
| `settings.py` | Reads a real drone's settings, for the simulator, `rates.py` and `preflight.py` |
| `rates.py` | Prints the settings that give a drone turn rates for flights by computer |
| `motors.py` | Turns a real drone's motors slowly, one at a time, to see that each is where it belongs |
| `module.py` | Shows a radio module's settings, sets them for flights, and pairs a drone |
| `setup.py` | Reads a setup file such as `real.example.toml` |
| `pipes.py` | Where a track's joints were measured to stand |

| In `pilots/` | What |
| --- | --- |
| `policy.py`, `inputs.py` | The learned pilot: the network, and how much it is told |
| `real.py` | Delays, and drones that differ |
| `steering.py` | Sticks that take a drone somewhere, for the pilot of first flights |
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
| `landing.py` | What counts as a landing |
| `careful.py`, `foresee.py`, `standing.py` | Taking off, hovering, slow laps and landing, for first flights |

| In `records/` | What |
| --- | --- |
| `blackbox.py` | Reads the blackbox files of Betaflight |
| `flightlog.py` | Writes and reads flight logs, the same for simulated and real flights |
| `recorder.py` | Fills them from a pilot that flies by camera |
| `footage.py` | Keeps the video next to the flight's log, and records flights by hand |
| `drive.py` | Copies of flight logs in Google Drive |
| `debrief.py` | What happened in a flight, compared with the simulator or another flight |
| `side.py` | A logged flight as numbers over time |
| `fit.py` | Works out from flight logs how late a drone obeys, how strong it is and more |
| `pages.py` | Web pages that work as one file, for the marked pictures |

| In `trials/` | What |
| --- | --- |
| `racers.py` | Racing one round pipes, and how it did |
| `places.py` | Where on the track its drones ended that did not get round |
| `pipe_pilots.py` | Which trained pilot flies round pipes, and what it needs |
| `best_run.py`, `best_film.py` | Finds the best run of a pilot, keeps all there is to see of it, and draws its film |
| `playable.py` | The flights that the page "Flights" can play: kept runs, logs and blackbox files |
| `filing.py` | Files logs in folders by track, passed and failed |
| `score.py` | Whether a flight passed, and its score out of 100 with what it was given for |
| `backdrop.py` | The one room that flights are shown in, made ready for the browser |
| `sheets.py` | The pictures that the network got in a flight, many on a sheet |
| `redrawn.py` | Draws the pictures of a simulated flight afterwards, from its log |
| `logged_run.py` | Turns a flight log into what the page plays |
| `blackbox_run.py` | Flies the sticks of a Betaflight blackbox file in the simulator, beside what the drone did |

| In `training/` | What |
| --- | --- |
| `ppo.py` | Learning by trying, for any kind of race |
| `train_circuit.py` | Teaching a policy to race round pipes, and testing it |
| `train_joints.py` | Teaching the detector of joints, and testing it |
| `rooms.py`, `rooms.toml` | Fetches those photos, and which rooms they are |
| `detector_figures.py` | Measures a detector's mistakes, for the stand-in that makes the same ones |
| `marking.py`, `tracing.py`, `labels.py`, `labels.html` | Turn a real video into pictures the detector can learn from |
| `measuring.py` | Measures from a video where a track's joints really stand |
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
| `shown.py`, `pilots.py` | What the screens show of a training, and of the tested pilots |
| `machine.py`, `past.py` | The graphics card, processor, memory and disk, now and through the last day, and which trainings are running |
| `gauges.py` | What there is to say of each of those numbers, in plain words |
| `jobs.py`, `flights.py` | The flights that the screens ask for, to find where a pilot's drones crash |
| `fly_again.py` | Flies a finished pilot again on the processor, as its own test flew it |
| `logbook.py` | Makes flight logs of new pilots, files all logs and copies them to Google Drive |
| `publish.py`, `door.py` | Send the site on the internet its files, and ask for its password |

| Elsewhere | What |
| --- | --- |
| `src/air65/cli.py` | The `air65` command, which starts each program by its name |
| `src/air65/leaving.py` | Has `kill` end a program as Ctrl-C does |
| `src/air65/paths.py`, `assets/` | Where the trained networks are, and the Air65 in full and in few triangles |
| `model/` | The Blender script that makes those two models |
| `cluster.example.toml`, `first-batch.toml` | What a cluster's settings file says, and a small batch to try one with |
| `modal.example.toml`, `modal-trial.toml` | What Modal's settings file says, and one short training to compare its cards with |
| `policies/joints.pt`, `pipes.pt`, `any-pipes.pt` | The joint detector, a policy for Tracks 1 and 2, and one for made-up ones |
| `policies/joints-made-up.pt` | The joint detector before it saw real rooms |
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
adds the pipes, the policy and its learning.

## Real-life conditions

Each simulated drone draws its own values and keeps them for a flight:

- What it sees is 20 to 50 ms old, and its sticks arrive 10 to 20 ms late.
- Each joint is typically 1 cm from where the plan has it, in each direction.
- Weight, thrust, motor lag, drag, inertia and battery differ from drone to drone: thrust by up to
  15 % and drag by up to 40 %, for example. The ranges are at the top of `real.py`.

The delays are in line with tAInyPilot's 36 to 70 ms. The other ranges are guesses until there is a
drone to measure. Options of `train-circuit` change all of these but the differences between drones.

**The room is a placeholder.** It is 10 m long, 7 m wide and 2.5 m high, which are made-up sizes.
Measure the real one once there is one, and put its sizes in the setup file and in `Room` in `room.py`.

## The camera and the joint detector

The simulated camera has a 160° lens tilted up 32°, and gives 320 by 240 pictures with motion blur,
lines read one after another, on-screen text and analog snow. Every training picture has its own room
and light: a made-up one, or [a real one](#teaching-the-joint-detector-in-real-rooms).

The detector is a small network that finds the coloured joints of the pipes, in
`policies/joints.pt`. One picture takes about 2 ms on an RTX 4090. This teaches one and tests it:

```bash
uv run air65 train-joints --minutes 40 --out runs/joints.pt
uv run air65 train-joints --test runs/joints.pt
```

It has never seen a real picture from the drone. It will probably need
[some real footage](#teaching-the-detector-with-real-video) before it works there.

## Flying by camera

`estimator.py` is a Kalman filter: nothing in it is learned. Between pictures it flies the
simulator's model of a typical Air65 with the sticks that were sent, and each picture pulls that
guess towards the joints that were seen. It is given the plan of the track, the battery's voltage
and a rough starting place. It is not told how strong its drone is, how much the air slows it or how
late the sticks arrive, and works all three out in flight. The drag took it from 86.5 % to 90.3 % of
drones finishing ten laps of Track 1 by camera, and from 90.1 % to 92.3 % on Track 2.

Drawing every picture for 1,000 drones would take over an hour, so most training and testing uses a
stand-in that finds, misses, shifts and invents joints as often as the real detector was measured to.
`detector-figures` measures that. With `--draw` every picture is really drawn, and the real detector looks at
it. Each drone keeps its camera's exposure, colours and on-screen text for a whole flight. Only the
radio's noise is new in each picture.

After its last lap a simple controller takes over from the policy, on what the filter works out. It
brings the drone back to where it stood, sinks until it must be standing on the floor, and stops the
motors (`careful.py`). A flight counts as landed if the drone touches the floor at under 1.2 m/s down
and 0.6 m/s sideways, less than 25° from level.

## Racing round pipes

The tracks people race these drones on are built from plastic pipe. The gates are one pipe wide, 61
cm, and stand close together. All 39 tracks that [RaceGOW](https://racegow.com) has published are in
`circuits.json`, beside three simpler ones for [first flights](#the-first-flights): Tracks 1 to 7 of
RaceGOW 6 are `track1` to `track7`, with 11 to 15 gates, and those of RaceGOW 1, 2, 3 and 5 are named
like `season5-track1`, with 6 to 29. RaceGOW 1 was raced with gates of 71 cm. Here its tracks have
the same 61 cm as the others, so they are a little smaller and tighter than the ones its records were
flown on. Of all these, `policies/pipes.pt` has only practised on the first two. A training practises
on Tracks 1 to 5 of RaceGOW 6 unless `--circuits` names others. Coloured joints hold the pipes
together, and they are what the drone looks for: from across the room a pipe is hardly wider than a
pixel, but a joint is a spot in a colour that few rooms have.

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
sent. It counts the gates itself, as nothing on a real
track would tell it.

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

## The wiki

[The wiki](https://github.com/benjaminrisbey/autonomous-drone/wiki) says how to train a pilot, what each
setting does and when to change it, what came of the ones we tried, and the way from a training to a
flight.

Its pages are in `wiki/`. Change them there: `wiki.yml` puts them on GitHub's wiki when they reach `main`,
over whatever was changed on the wiki itself. `tests/test_wiki.py` holds them against the programs: every
command has to be one they take, every option of `train-circuit` has to be told of, and what is called
usual has to be so. So whoever adds an option there writes a line for the wiki too, best with what came
of trying it.

## The training dashboard

One site in the browser, with four pages. A menu along the top of every page has a block for each, which
says what goes on there now and leads to it:

- **Now** and **Pilots** show every training. Now is the one that is running: how far it is, what it was
  told, and how the learning works. Pilots is all that was trained, and how the pilot of each flies.
  That is what this section is about.
- **Flights** [plays any flight again](#watching-flights), in 3D.
- **Fly** is [the ground station](#the-ground-station), which flies the drone.

Going back to a page opens it as it was left.

```bash
uv run air65 dashboard                        # then open http://localhost:8780
uv run air65 dashboard --runs runs ../other/runs --port 8781
```

The menu is the same on every page and in every width of window: the four pages, the search over
everything, how long the drones have flown in training, the clock, and what the computer that is worked
on has to say. On Fly the same places say it of the drone: its track and pilot, its video, its radio,
its battery and its motors. On a phone the four pages are at the foot. In a large window a whole page is
in sight, and what is longer than its part scrolls inside it. In a smaller one the parts stand in two
columns or in one.

**One thing is done one way on every page.** A button is two plates, its name and its key or sign: the
black one with a lime end is the main one of its part, a red one stops or takes something away, and a
hatched one can't be pressed now. What is chosen is lime, and what the mouse or the keyboard is
on is blue. A box with a small arrow opens a list to choose from, wherever it is pressed. All that
opens over a page has a black bar with its name and "Close" at its right, and `Esc` closes it.

**The parts of every page can be made larger or smaller**: drag the line between two of them. The
neighbours make room. A double click on the line puts it back, and so does the button that shows after
a drag, for the whole screen. Each browser keeps its own sizes, for each width of window that has a
layout of its own. On Fly the buttons that stop and land the drone stay where they are, whatever is
dragged. In a window under 1,100 pixels across nothing is dragged.

### Keys

`?` lists every key of the site, and a button that has a key wears it. Those of Vim are only the ones
for lists:

| Key | What it does |
| --- | --- |
| `j` `k` | Down and up the runs, the pilots, the flights or the tracks to fly, and from the first of them up to the buttons and drop-downs over the list. Also along an open drop-down. Where there is no list, the page scrolls |
| `gg` `G` | To the first and the last |
| `/` | Search the runs, the pilots, the flights, the tracks and the pages |
| `Enter` | Open what is marked, or choose it |
| `Esc` | Close what is open. In a field it leaves the field first |
| `1` to `4` | The four pages: Now, Pilots, Flights, Fly |
| `f` | Find in the list of the page |
| `x` | On Pilots: tick a pilot, to hold it against others. Once more, and it is unticked |
| `t` | On Pilots and Fly: all the tracks to choose from. `h` `j` `k` `l` go along them, `[` and `]` to the season before and after |
| On Flights | `Space` plays, the arrows go a frame, with `Shift` a lap and with `Alt` a millisecond, `Ctrl` and an arrow change the speed, `Home` goes to the start, `v` goes to the next view, `c` opens all the flights to pick from, `o` shows the whole track, `t` goes to the next tab, and `W` `A` `S` `D` `Q` `E` fly the camera |
| On Fly | Holding `Space` for a second starts, `L` lands, `Esc` stops, `R` says that nobody is near the track, `Enter` connects the drone and clears a flight that is over, `p` practises or plays the last flight, and `c` makes the camera or the track the large picture |

**None of those for lists flies the drone.** While the motors run, the site hears only `Esc`, `L` and
`c`, on every page: `L` lands and `Esc` stops, whatever is open. A browser extension that takes keys
itself, such as Vimium, has to be switched off for the site, or `L` and `R` may never reach it.

There is room for a batch of fifty trainings and more. On Now each has a line: those that learn, the
ones in trouble first, then those that wait and those that are over. A run is held against the run it
went on from and against its sister runs.

**Pilots has all of them, shown in one of three ways.** On *one track* each training has a card. It says
the two things that count of its pilot there: how many of its test drones flew clean, as a bar, and how
long three laps took, beside the best human's. The cleanest comes first, or the fastest, the newest or
by name, and a training that has no result there says why. On *all tracks* every test stands in one
wall, a row for each pilot and a column for each track, under the best human's times. A press on a
track's name puts the pilots in its order. *Over time* draws every training where it ended and as high
as its drones flew clean, with a line to the one it went on from. Under that is the way to one of them,
step by step: what was new in each training, and what that gave.

One row over them narrows them, in each of the three: a field that finds the trainings of which all the
words typed into it are said, and drop-downs for the state of a training, its kind, the tracks it
learned on, how clean it flew and when it ran. Each choice says how many it would leave, what is set is
lime, and "Show all" takes it all back.

A press marks a pilot. At the left then stand all of its tests, each with a mark where the standard
pilot is, more of the track that is shown, and what its training was. A second press, or `Enter`, opens
that training on Now. Up to eight pilots can be ticked. Those are held against each other in a box under
the others: what each did on the track, the settings they don't share, each value once with the pilots
that have it, and their curves on one chart. The address of the page keeps what was asked for, so that a
bookmark brings it back. An address of Runs or Compare, which were pages of their own once, leads to
Pilots.

The menu says how long the simulated drones have flown in all, in years and days, counted as if they
flew one after the other. Tens of thousands fly at once and faster than the clock, so an hour of
training comes to months of flying. Each run says the same of itself.

The site is light or black, as the computer is set, and `?` can keep it at one of the two. The browser
extension Dark Reader is asked to leave it as it is. A page that is left open starts anew by itself
once there is a newer version of it, and shows what it showed before. It waits with that while a drone
is in the air.

The computer's numbers are at the right of the menu, and a press on them opens the rest: how each went
through the last hour, the highest it was, and why it is yellow or red. For the graphics card that takes
in its fans, its power, and how many degrees are left before it slows itself down.

It shows the runs in `runs/`, or in the folders after `--runs`. A run is what a training leaves there
under one name, its log and the files it saves:

```bash
uv run air65 train-circuit --circuits track1 track2 --out runs/both.pt >> runs/both.log 2>&1
```

A training that is running is found by itself, wherever it writes, and its folder is shown as well. A
run that was copied from one of these folders into another is still one run, and is shown once.

**Trainings on other machines are on the same page.** What `air65 cluster fetch` brings back, in
`runs/machines`, is shown beside what runs here: each run says which machine it is on, how long its job
there may still go on, and why it waits or was ended, and Pilots can show those of one machine only. They
are shown as they were when they were last fetched, and the page says how long ago that was. If no word
has come for longer than two fetches should take, a training is out of touch: whether it still runs
can't be told from here. The numbers in the menu stay with this machine.

A training also keeps a journal beside its pilot, `runs/both.journal`: the commit of the code it was
started from, its command, and with every line it prints five numbers of the learning itself, which its
log doesn't hold. For a run that has one, Now draws those numbers too, and so does the chart of the
pilots that are ticked on Pilots. Now also checks two more things for its health, and says where the run
came from. What a number means is said when the mouse rests on the name of its chart. A run from before
there was a journal is shown as it always was.

| Page | What it shows |
| --- | --- |
| Now | One run: its state, how far it is and when it will end, its curves with those of another run behind them, whether it is healthy, its tests and where its drones crash, everything it was told and its files, and what happened to the trainings lately |
| Pilots | Every training, with how its pilot flies: as cards on one track, as a wall of all tracks, or over time with which went on from which. Each is held against the standard pilot and the best human. Up to eight that are ticked: what each did, the settings they don't share, and their curves on one chart |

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

Under such a name it shows everything, and starts nothing but practice in Fly: a pilot is flown
again only for the machine itself. That also holds for a request that says it was handed on
(`X-Forwarded-For`), whatever name it came under.

**It can also stand on the internet**, so that no computer at home has to be on: see "On the internet".

**It flies a pilot again when asked.** A training's test says how many drones got round, not where the
others crashed. On Now a finished pilot can be flown again as its own test flew it: 400
drones for ten laps to find where they crash. That is done by `air65 fly-again`
on the processor, at low priority and one flight at a time. Beside a training it took five minutes to
find them. What it finds is kept in `~/.cache/air65-dashboard`,
or where `--kept` says, under the fingerprint of the pilot's file, so that each is made once.

**It holds a pilot only against one that was tested alike.** A training tests its pilot in the
conditions it trained it in: how late its video and sticks are, how well the angle of its camera is
known, and whether it flies by its camera at all. In harder conditions fewer drones get round, which
says nothing against the pilot. So the wall of all tracks on Pilots groups the pilots by how they were
tested. Where one was tested differently than the pilot it is held against, Now says so, and in what,
and Pilots calls it "Other test", in place of better or worse.

## Watching flights

The dashboard's page "Flights" plays any flight again, live and in 3D. Beside it stands what the drone
did, saw and believed at every moment: its laps, its tilt and sticks, the air to the nearest pipe, its
motors, how fast it turns, and the joints that were found, missed or made up in the network's picture.

**The list** has every flight there is, the best score first, with a small drawing of its track. Its
field finds in it by what is typed, a track, a pilot or a day, and offers what is asked for most with
one press: the newest, today's, the real ones, those that touched a pipe or lost their way. The
drop-down beside it puts the list in order, by score, time or date. It is read again whenever it is
opened. On every track the flight with the best score is marked "Best", and the newest "New". The list
shows the logs in the folder `logs` beside each folder of runs, the runs that `air65 best-run` kept, and
Betaflight's blackbox files.

**To pick among many**, the button "All flights" under the list, the box with the flight's name, or `c`,
opens them all: the seasons, then the tracks of one, then the flights of a track, as cards or as a
table. Over the flights are drop-downs for the track, the pilot, how it ended, when it was flown, its
score, speed and air, and the order, and tabs for all of them, those that went well, those that went
wrong and the real ones. In the table a press on the name of a column puts the flights in its order, and
`x` marks two flights to compare. A card is called by the pilot that flew. It leads with the time of its
best three laps and how far that is from the best human's, and has a bar for each of those laps, with a
line across it where a lap of the best human ends. Of a flight that fell, the card says where it fell
and how many gates it had passed, and the panel beside the cards draws its way on the track, with a
cross where that ended.

**The score** is out of 100, and the page shows what each part was given for. What a flight cannot
tell is not counted. A crash, also one while landing, is a failed flight, and so is one
that came down more than 50 cm from its spot. For the landing it counts
how far the drone came down from the spot where it stood, by its own reckoning, and how far it was
turned from how it faced there. A yellow X, painted on the floor, marks that spot. The logs of older flights don't
have it, and those were not flown back to it.

**A flight that is opened plays**, and repeats until it is paused. The drop-down beside the play button
sets the speed, from a tenth to four times. The left and right arrow keys go exactly one picture of the
drone's camera back or on. With Shift they go a whole lap, with Alt a single millisecond, and with Ctrl
the flight is played slower or faster. While a key is held it runs on, and ever quicker. Things were
written down only every 10 ms, so the page says whether the moment shown was recorded or filled in
between.

**Five tabs** under the picture, which `t` goes through, show the laps, how the drone turned against
what was asked of it, the whole flight, what was seen, and what the log says as text, in step. A log
has the sticks but not the motors, so the simulator's drone is flown with the same sticks to work them
out. All [keys](#keys) are listed on `?`.

**Six views** are tabs on the picture, which `v` goes through: from behind the drone, from on board,
round it, from above the track, from a fixed place beside the track, or from anywhere. Drag to turn
and turn the wheel to go nearer. The view stays when another flight is opened. "Camera" shows what the
drone's camera took last, with the joints that were found, missed or made up. "Compare with", on the
picture, flies another flight of the same track beside this one.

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
"Open a file" and then "Choose a file", drop it on the page, or copy it (`.bbl` or `.bfl`) into `logs`. The page plays each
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
error is not tried again by itself. One that has learned something goes on with the code it began
with; `--new-code` gives it this commit's.

**What comes back** is in `runs/machines/NAME`: the same files as from a training here, and
`machine.json` with what the cluster says of each. Logs come every time, and pilots at the start and
once they stop changing, because they are large. Nothing is ever deleted, neither there nor here.

### On a computer of your own

A computer with a good graphics card can be such a cluster for your others, with one card and a queue: one
training runs, and the rest wait. On that computer, which needs Ubuntu with systemd, also within WSL, and
this repository with its packages:

```bash
sudo training-queue/install.sh "ssh-ed25519 AAAA... laptop"    # the public key of the other computer
```

That installs Slurm and an ssh server, which takes keys only and listens on that computer alone. So its
dashboard shows the queue as well. To let your other computers in and nobody else, have
[Tailscale](https://tailscale.com) pass the port on to them, on that computer, in Windows if it is there:

```bash
tailscale serve --bg --tcp 2222 tcp://localhost:2222
```

On the computer that sends, in `~/.ssh/config`:

```
Host air65-queue
    HostName that-computer
    Port 2222
    User your-name-there
    IdentityFile ~/.ssh/the-key
    IdentitiesOnly yes
```

```bash
cp training-queue/queue.example.toml my-queue.toml
uv run air65 cluster send my-queue.toml first-batch.toml
uv run air65 cluster fetch my-queue.toml --every 60
```

Nothing has to stay on there but the computer with the card: a training goes on without the one that sent
it, and `fetch` brings the rest later. After a restart of the computer with the card, the training that ran
begins again from its last save. Trainings that are started there by hand don't wait in the queue, so send
those to it too.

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

**A training can tell your site on the internet of itself**, every half minute, so that it can be watched there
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
uv run air65 remote policies/pipes.pt --circuit track1 --simulate --laps 3 --log logs
uv run air65 debrief logs/A.jsonl                    # numbers and events
uv run air65 debrief logs/A.jsonl logs/B.jsonl       # two flights side by side
uv run air65 debrief logs/A.jsonl --again            # what today's filter makes of it
```

A log has a line for every picture (when it arrived, and the joints found in it), every radio frame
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

"Open a file" on the page of flights lists what is in Google Drive. A flight that is on this computer too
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
uv run air65 dashboard                       # shows the trainings, and Drive's flights in "Open a file"
```

On Arch Linux, `laptop/set-up.sh` does it all, brings it up to date when it is run again, and starts the site
at each sign-in, with "Air65" in the app menu.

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

From then on the logbook sends every half minute how the trainings go, and every five minutes all that is
new: trainings, pilots, and flights with
their scores as the page shows them, but no videos, no rooms and nothing over 50 MB. What the camera saw
goes along for the best flight of each track and the newest. A flight that is gone here goes there too, and
nothing else is deleted there. `air65 publish --list` names it all. With them goes which trainings run and
how that computer is doing, so the site shows the time left, the health checks and the machine's numbers as
the site at home does. It calls the computer "Desktop", or what `name` in `site.toml` says. Once nothing has
come for three minutes, it says so and counts nothing on. The key only lets files into one folder, so whoever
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

To watch a flight again, open the page ["Flights"](#watching-flights).

`--again` shows the logged pictures and sticks to the filter as it is now, so a change to it can be
tried on flights that have already been flown.

`flightlog.py` and `debrief.py` don't know whether a flight was real. `remote.py` writes the same logs
for a real drone and for its stand-in.

## A real drone

**No real drone, radio or video receiver has been connected to this yet.** It was written from the
published specifications and tested against stand-ins.

```bash
uv run air65 remote policies/pipes.pt --circuit track1 --simulate --laps 3 --log logs   # no hardware needed
uv run air65 remote runs/mine.pt --circuit track1 --simulate --tune air65-ii-racing --camera-deg 35
cp real.example.toml my-drone.toml                                                # then fill it in
uv run air65 remote --setup my-drone.toml --video-only                  # look, don't fly
uv run air65 remote --setup my-drone.toml --log logs                    # take off, hover, land
uv run air65 fit logs/*_real_*.jsonl --setup my-drone.toml --delay      # how late it obeys
uv run air65 remote --setup my-drone.toml --log logs --laps 1           # a slow lap
uv run air65 remote policies/pipes.pt --circuit track1 --setup my-drone.toml --log logs
```

Fly them in that order, once the pipes are up: the drone finds its place by the joints its camera sees, so it
can't even hover without them. `--circuit` says which track stands there, `track1` if you leave it out.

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

The motors don't start with less than 20 pictures a second, without two joints in view, or if the drone
is silent, in failsafe, armed, not in acro mode or under 4.0 V. `remote.py` asks for the word `go`, so an
Enter that was pressed too early starts nothing. They stop, and don't start again, when

- the pilot program hangs, crashes or is killed. Another process does the sending, and it notices within
  0.1 s. Without it the radio module would repeat the last sticks for a second.
- the video stops for 0.3 s, or for 0.5 s shows something other than what the pilot expects, as after a
  crash; or a racing pilot gets through no gate for 2 s, as when the drone hangs in a pipe and sees just
  what it expects there. In 77 crashes of racing stand-ins among pipes the motors stopped after 1.1 s
  typically, and 4.2 s at worst.
- it flies slowly and stays 0.4 m from where it steers for 0.3 s. Of 24 stand-ins that were held still on a
  slow lap this noticed half within 0.8 s, and the last after 1.7 s.
- the drone says nothing for 2 s, says it has switched its motors off, or is tilted very differently from what
  the pilot believes; or its battery is empty.
- the pilot believes it is outside the room, falls behind, or has flown for two minutes; or that it lies
  on the floor on its way back, for 0.3 s.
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
gate. A race can also end 0.2 m above the floor and on the way down, and tilted by up to 80°, so it
first levels out and stops sinking, and brakes hard a fifth of a second later. Flying up and back over the pipes was worse, because a camera that is
tilted up sees no joints from there. Without a policy it flies on round the lap and lands on the mark.

Of 950 to 985 simulated drones a track that had flown three laps, with joints 1 cm off, weak motors and a
video that freezes now and then, so many landed. The three small tracks had a policy that flies 3 m/s:

| | `track1` | `track2` | `track3` | `track4` | `track5` | `box` | `orbit` | `clover` |
|---|---|---|---|---|---|---|---|---|
| Straight back | 99.1 % | 100 % | 99.6 % | 99.8 % | 100 % | 99.7 % | 99.7 % | 99.7 % |
| Seconds from the last lap to the floor | 5.9 | 5.5 | 6.8 | 4.5 | 5.7 | 5.7 | 7.0 | 5.7 |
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

The detector has only ever seen drawn pictures. It can learn from a real video as well, and nobody has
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
does in another room. `marking` also prints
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
`video-sender-windows`. Keep its folder `firmware` beside the program. The adapter needs another driver first,
as fpv-snowcatcher's user guide explains, and is no Wi-Fi adapter as long as it has that. Then, in PowerShell:

```powershell
$wsl = (wsl hostname -I).Trim().Split(' ')[0]   # another one after every restart of WSL
.\video-sender.exe --test --to "${wsl}:5599"    # without the adapter: a made-up radio signal
.\video-sender.exe R1 --to "${wsl}:5599"        # the drone, on channel R1. Enter or Ctrl-C stops it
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
`cargo build --release` in `video-sender/`, and the firmware that its README names.

Any other program can send pictures in the same way: 320 x 240 x 3 bytes of red, green and blue each, with
nothing in between.

### The radio module

A RadioMaster Ranger Micro takes sticks over its USB plug, once its pins say so. Plug it in with its antenna
on, wait a minute for its light to breathe green, and join its Wi-Fi `ExpressLRS TX` (password `expresslrs`).
On `http://10.0.0.1/hardware.html`, set both CRSF pins, RX to 3 and TX to 1, and untick Enable Backpack.
Save, and plug it in again. Both pins were 13, which is the way back to a handheld radio. In the setup
file, `baud` is 115200.

```bash
uv run air65 module --setup my-drone.toml             # what it is set to
uv run air65 module --setup my-drone.toml --prepare   # set what flights need
uv run air65 module --setup my-drone.toml --pair      # pair it with the drone
```

Start it within a minute of plugging the module in, before it opens its Wi-Fi again. `--prepare` sets
25 mW, the least that this module has, 250 packets a second, Wide, and telemetry in one packet of eight.
In the UK and the EU, RadioMaster asks for the module's `LBT` firmware, which listens before it sends. For `--pair`, plug the drone's
battery in, out, in, out and in again. Nothing here sends sticks, so the motors can't start. **A real
Ranger Micro has answered it, but no drone has been paired yet.**

### Is each motor where it belongs?

If its motors were ever unplugged, look before the drone takes off: with two of them swapped it flips over.
With the drone on USB and its battery in, this turns one after the other, slowly, for two seconds each, and
only when you press Enter:

```bash
uv run air65 motors
```

It's best done without propellers. If they stay on, tape the drone down by its frame, keep your hands away and
wear glasses. Seen from above, the rear right and front left motors of an Air65 II turn anticlockwise, and
the other two clockwise.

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

This first reads the settings and lists what is in the way: another Betaflight than 4.5 or 2026.6, an arm switch that
isn't on AUX1, a mode that levels the drone by itself, no turn rates for the computer, telemetry that is off,
a deadband, a failsafe that lets the motors run on, and so on. A listing that was cut off is refused. Then 60 simulated drones with those settings, that camera angle and that video delay fly the laps,
and at least 48 of them have to finish. That takes 10 to 30 seconds on the processor. `remote.py` does both
before it asks to start the motors, and won't fly if either fails. It can only know the settings in the file,
so save a new one after every change to the drone.

Training can use the same file: `air65 train-circuit --tune my-drone.txt --camera-deg 35`.

### The ground station

```bash
uv run --group real air65 dashboard           # then open http://localhost:8780 and choose Fly
```

Start it on the computer that the radio module and the video receiver are plugged into, in the folder
with `my-drone.toml`. Fly then says what a real flight needs, and has a button that connects the drone
and one to practise with a simulated drone, which needs no hardware. It is `remote.py` with a page in front of it: the same pilot, the same limits, the same rehearsal and the same flight logs. **Like the
rest of this section, it has only ever flown the stand-in**, and met a real video and a real serial
line only as a recording and a pretend module.

What it adds is the time on the ground. It can be started before anything is plugged in:

- The setup file, the drone's settings, the video and the radio are each looked at ten times a second
  and opened again by themselves. The camera can be watched with no radio connected, and a file that
  is saved or a cable that is plugged in is noticed without a restart.
- **Checks** lists what a flight needs, in the order to see to it: the setup file, the
  drone's settings (what `air65 preflight` says), the video, the track in view, the radio module, a
  drone that answers in acro mode with its motors off, the battery, the rehearsal, and your word that
  nobody is near (`R`). Whatever is missing says what to do about it. `R` comes last: it counts only when
  nothing else is missing, for two minutes, and not over a battery that is swapped.
- **Next flight** has the track at its top. A press on it, or `t`, opens all the tracks as posters, a
  season at a time, with the gates of a lap and the best human's three laps. It is the one way to choose
  a track that Pilots has too. The track can't be changed in the air.
- Under it are the plan, a hover, slow laps or a race in the order the first flights should go, the
  laps, for a race its pilot, and the battery. Hold `Space` for a second to start. `Esc` stops the
  motors at any time, also while they are being started. `L` lands. `Enter` clears a flight that is
  over.
- **Stop and Land never move.** They stand at the same place whatever a flight does and whatever is
  dragged, and while the motors run they stand there on every other page of the trainings too.
- After a flight, a card over the large picture says what stopped it and why, with the last two
  seconds in numbers: pictures a second, the longest wait for one, how much of what it saw fitted its
  map, where it believed it was, the battery. After a hover it works out how late the drone obeys, as
  `air65 fit --delay` does, and can write that into the setup file (the file as you wrote it is kept). With a simulated drone it doesn't.
  That takes some minutes. It and the rehearsals run in processes of their own, so the next flight
  needn't wait for them and isn't held up by them.
- While it flies, the video says how late the sticks left at worst and how many pictures were dropped
  or came too late to use.
- **Copy report** puts all of that into the clipboard as text, with the checks and what happened. The
  same lines are kept in `station.log` beside the flight logs.
- **The large picture** shows what the drone's camera sees, or the track in 3D. `c`, or the button
  "Large" on the small one, has them change places. Every flight begins with the camera, and one of a
  simulated drone, which has no video, with the track.
- **Play it** opens the flight that has just ended in Flights, where every older one is too.
- **Limits** says what stops the motors, and "Change limits" sets it. The button with the drone's name
  has what the setup file says of this drone, and ends the practice or disconnects the drone.

The ground station is a program of its own, so nothing of the dashboard is between `Esc` and the motors,
and a flight goes on if the dashboard ends. It can also be started without the button, and the page
finds it:

```bash
uv run --group real air65 station                    # the drone that my-drone.toml describes
uv run air65 station --simulate                      # a stand-in, with no hardware at all
uv run air65 station --simulate --setup my-drone.toml   # a stand-in of that very drone and room
```

Round pipes, a race is flown by the newest pilot in `runs/latest/`, on the tracks it has practised, and
otherwise by `policies/pipes.pt`. Fly can choose another.

The trainings can be looked at during a flight. Their pages then have the buttons to land and to stop
it where Fly has them, and `L` and `Esc` work too. Flights is another page, which would leave the drone
alone, so the menu doesn't open it while the motors run. Another device that may look at the dashboard, such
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

**Don't fly a policy that learned with the old gains on a drone with the factory ones.** In a test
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
