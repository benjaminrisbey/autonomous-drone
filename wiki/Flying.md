## Get the drone ready

> [!IMPORTANT]
> No real drone has flown this yet. All of it was tried with a simulated one.

1. In Betaflight's command line type `diff all`, and save what it prints as `my-drone.txt`.
2. Let the program read it. The first command prints the lines to paste into Betaflight, the second says what is in the way. Save a new file after each change.
3. Copy the example of the setup file, and fill in your video, radio, camera angle and room.
4. In the ExpressLRS menu of the radio module set **Telem Ratio** to 1:16 or 1:8. At its usual setting the drone speaks too seldom, and the motors don't start.
5. Take the **propellers off** and look at the video.

```bash
uv run air65 rates my-drone.txt
uv run air65 preflight my-drone.txt --circuit track1 --camera-deg 35
cp real.example.toml my-drone.toml
uv run air65 remote --setup my-drone.toml --video-only
```

## First flights, in this order

These three come before a race track. All are made of the same cube of twelve pipes:

![Orbit goes round the cube, box goes through it and back beside it, clover goes through it four times](pictures/first-tracks.png)

Start the site on the computer that has the radio and the video, and open Fly. Practise there with a simulated drone until you know the keys.

```bash
uv run --group real air65 dashboard
```

Choose the track at the top left: **Mine** has orbit, box and clover, **RaceGOW** the race tracks by season.

1. **Hover.** Five seconds. Fly then works out how late the drone obeys: save that.
2. **Orbit**, one slow lap. It never comes near a pipe.
3. **Box**, then **clover**, one slow lap each.
4. **Track 1**, one slow lap, then three.
5. **Race**, with the standard pilot.

Go on only when a step has gone well a few times. Put a net or a mattress under the drone: stopping means that it drops.

## Each flight

1. Put the drone on its mark, within 10 cm and facing the right way.
2. See that everything in **Before take-off** is green.
3. Press `R` once nobody is near the track. It counts only when everything else is green, and for two minutes.
4. Hold `Space` for a second.

![Fly before take-off: on the right the checks, of which only the room is still red, and on the left the button that says that nobody is near](pictures/fly-before.png)

In the air, the track from above shows where the drone thinks it is and which gate is next. Both pictures are of a practice flight, so there is no video in them.

![Fly in the air: the drone as an arrow on the box track, the way it has flown in yellow, Stop motors and Land on the left](pictures/fly-in-the-air.png)

| Key | What it does |
| --- | --- |
| `Esc` | Stops the motors at once. The drone drops |
| `L` | Lands |
| `1` `2` | The camera, or the track from above |

> [!IMPORTANT]
> Keep the window with Fly in front, or the keys don't reach it. Only this computer can stop the real drone: a phone can't.

## It won't start

| What it says | What to do |
| --- | --- |
| Too few of the rehearsal landed | Before each flight, simulated drones with your settings fly it, and 80 % have to land. Check the camera's angle and the delay in `my-drone.toml`. |
| Too few pictures | It needs 20 a second. Look at the video's cable and channel. |
| It stays on the floor | It isn't sure where it stands. Put it on the mark and see that the coloured joints are in its picture. |
| Another device can't start it | On purpose. A phone can only fly the simulated drone. |

## Learn from the flight

**Flights** plays it and gives it 0 to 100 points:

![Flights: the drone seen from behind on Track 5, with its score, speed, motors, laps and what its camera found](pictures/a-flight.png)

The debrief says it in words:

```bash
uv run air65 debrief logs/THE-FLIGHT.jsonl
```

Then have your own drone measured. After a hover, only how late it is. After laps, leave out `--delay` and it also finds its strength and the camera's angle:

```bash
uv run air65 fit logs/*_real_*.jsonl --setup my-drone.toml --delay
uv run air65 fit logs/*_real_*.jsonl --setup my-drone.toml
```

Copy the lines it prints into `my-drone.toml`. From then on the rehearsals fly your drone, and so does a training with `--tune my-drone.toml`. If the logbook has sorted the logs into folders, they are at `logs/*/*/*_real_*.jsonl`.

## Measure the track

Pipes are never exactly where the plan has them. Carry the drone once round the track with the propellers off, slowly, a metre outside the pipes and with the camera towards them. Then name the file it makes as `measured` in `my-drone.toml`.

```bash
uv run air65 footage --setup my-drone.toml --log logs
uv run air65 measuring logs/by-hand.jsonl --setup my-drone.toml --circuit track1
```

The first one says what it called its log: put that name into the second.
