A small drone, a BetaFPV Air65, that is to race round tracks of plastic pipes by itself. A computer on the ground watches its camera and moves its sticks. How to do that is learnt in a simulator, and this wiki says how to train it, what to change, and how to get from a training to a flight.

![The simulated drone turning round a white pipe with pink joints, with its path behind it and the next gate marked in yellow](pictures/round-the-pipes.png)

Most of it is watched on **the site**, which has four pages: Now and Pilots for the trainings, Flights, and Fly. This opens it:

```bash
uv run --group real air65 dashboard
```

## The whole way

It is a circle: each flight shows what the next training should be about.

```mermaid
flowchart LR
    A[Find what<br>goes wrong] --> B[Change<br>one thing] --> C[Train] --> D[Judge] --> E[Practise] --> F[Fly] --> A
    D -- worse --> B
```

1. **Find what goes wrong.** Now shows where a pilot's drones crash. Flights shows how one flew.
2. **Change one thing.** Pick the [setting](Settings#which-one-to-change) that is about it, and leave the rest.
3. **Train.** Go on from the best pilot so far: [the command](Training#make-a-good-pilot-better).
4. **Watch.** Now says [whether it is healthy](Training#is-it-going-well). Stop it early if it isn't.
5. **Judge.** Hold it against the old pilot on Pilots: [how](Training#is-it-better-than-the-old-one).
6. **Keep the better one.** [Make it the standard pilot](Training#make-it-the-standard-pilot).
7. **Practise.** Fly it on Fly with a simulated drone.
8. **Fly the real drone**, [slow flights first](Flying#first-flights-in-this-order).
9. **Learn from it.** [Measure the drone](Flying#learn-from-the-flight) from its log, and train on what was found.

## Which page for what

| You want to know | Open |
| --- | --- |
| Is a training going well, and when is it done? | **Now** |
| What was a run told? Where do its drones crash? | **Pilots**, the pilot, then "Open training" |
| Which pilot is best? | **Pilots** |
| Did my change help? | **Pilots**, with both ticked |
| What happened in a flight? | **Flights** |
| Practise, or fly the drone | **Fly**, on the computer that flies |

## Words

| Word | What it means |
| --- | --- |
| **Pilot** | What a training makes: a file that turns what the drone knows into stick movements. |
| **Run** | One training, with its pilot, its log and its settings, all under one name. |
| **Update** | One round of practice for all drones at once. A training is 1,500 to 3,000 of them. |
| **Reward** | The points a drone collects: 1 for each metre along the track, half a point for each gate, and less than nothing for a crash. The pilot learns whatever brings the most. |
| **Ten clean laps** | The test at the end. 1,000 drones a track try ten laps from the floor, and the share that makes it is the score. |
| **Best three laps** | The quickest three in a row, as in a race. The time told is that of the middle drone. |
| **Rougher simulator** | The same with one weaker motor and video that freezes now and then. The real drone will be more like this. |
| **Standard pilot** | The one that Fly uses for a race, in `runs/latest`. |

## Where things are

All commands are typed in the project's folder, on the computer that does the work.

| File | What it is |
| --- | --- |
| `runs/NAME.pt` | The pilot. Saved every ten seconds. |
| `runs/NAME.log` | What the training printed. The site reads it. |
| `runs/NAME.journal` | Its command and how the learning went. |
| `runs/NAME.progress` | What it goes on from after a stop. |
| `runs/latest/` | The standard pilot. |
| `my-drone.toml` | All that is known of your drone and room. |
| `logs/` | A log and a video of each flight. |
