The five tracks it races on. The numbers are the gates in their order, and a lap goes from purple to yellow.

![Tracks 1 to 5 of RaceGOW 6, drawn as white pipes with the way round them](pictures/race-tracks.png)

There are 34 more: `track6` and `track7`, and those of RaceGOW 1, 2, 3 and 5, from `season1-track1` to `season5-track8`. `season5-track1` has the fewest gates, 6, and `season5-track8` the most, 29. Name them in `--circuits` to practise on them.

## Make a good pilot better

This is the usual training. It goes on from the standard pilot, so it only has to learn what is new. The options here are the ones that pilot was trained with: change one, and give the run a new name in **both** places at the end.

```bash
uv run air65 train-circuit \
    --circuits track1 track2 track3 track3 track4 track4 track5 \
    --carry-on runs/latest/pipes.pt --updates 2500 --drones 32768 --seed 0 \
    --by-camera --know-itself --entropy 0.003 --standing 0.3 --start-off 1 90 \
    --crash -15 --missed -15 --close -20 --guarded \
    --tune air65-ii-racing --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 \
    --weak-motor 0.15 --freezes 0.2 \
    --resume --out runs/mine.pt >> runs/mine.log 2>&1
```

Tracks 3 and 4 are named twice, so they get twice the practice. They are the hardest.

The run shows up on Now by itself. If the computer stops, type the same command again: `--resume` goes on from the last save.

## Start from nothing

Only for a new kind of pilot. It takes two trainings. The first is told where it is, which is quick to learn. The second has to find that out by camera.

```bash
uv run air65 train-circuit --circuits track1 track2 --tune air65-ii-racing \
    --look-ahead --updates 3000 --out runs/told.pt >> runs/told.log 2>&1
```

```bash
uv run air65 train-circuit --circuits track1 track2 --tune air65-ii-racing \
    --by-camera --carry-on runs/told.pt --updates 2500 --drones 32768 --entropy 0.003 \
    --video 4 8 --sticks 1 3 --measured-to 1 --camera-deg 35 \
    --out runs/mine.pt >> runs/mine.log 2>&1
```

## Is it going well?

Look at the reward and the crashes on Now. In a training that goes on from a good pilot the reward may dip at first, then climbs slowly and levels off. This is how that looked for **wild26**, with the two before it in grey:

![The reward of wild26: it jumps up at once, sinks a little until the middle and then climbs to the end](pictures/reward.png)

The checks say the rest:

| Check that fails | What to do |
| --- | --- |
| **Still writing** | It hangs or has died. Read the end of its log, then start it again with `--resume`. |
| **Numbers are sound** | The learning broke down. Going on won't mend it: start again from the last good pilot. |
| **Reward holding** | It is forgetting. If that lasts for a few hundred updates, stop it. |
| **Updates are gentle** | It changes too much at a time. Try a lower `--entropy`, or go on from a better pilot. |
| **The judge foresees** | It can't tell yet what its flights will bring. Normal early on, a bad sign late. |
| **Speed steady** | Something else uses the card. One training at a time is the quickest. |
| **Card has room** | Close what else uses the card, or halve `--drones`. |

## Is it better than the old one?

1. Look at **ten clean laps** first, on every track, then at the time. A crash costs more than a tenth of a second.
2. Compare only pilots that were tested alike. On Pilots, "All tracks" puts them in groups, and one that was tested differently than the standard pilot is called "Other test".
3. Mind the luck. With 1,000 drones a track, two equal pilots can be 27 flights apart. Less than that is no answer.
4. Train the same again with another `--seed`. If both are better, it was the setting.

Tick up to eight pilots on Pilots. A box under the others then holds them against each other: what each did on the track, what they were told differently, and their curves. Here **wild27** had a speed limit and no extra practice on Tracks 3 and 4, and came out worse:

![Compare with wild26 and wild27: their rewards, what differs, a red Worse for wild27, and their tests](pictures/compare.png)

To test a pilot again, give it the conditions it is to be tested in:

```bash
uv run air65 train-circuit --test runs/mine.pt --circuits track1 track2 track3 track4 track5 \
    --by-camera --know-itself --tune air65-ii-racing --video 4 8 --sticks 1 3 \
    --measured-to 1 --camera-deg 35 --weak-motor 0.15 --freezes 0.2
```

## Make it the standard pilot

This is done by hand for now, or by asking Claude:

1. Copy the folder `runs/latest` to `runs/latest-before`. That is the way back.
2. Copy the new pilot to `runs/latest/pipes.pt`.
3. Write into `runs/latest/pipes.json` its name, the drone and the delays it learned with, its tests, and the SHA-256 of the pilot's file.

If the two files don't belong together, they are refused. To try a pilot without this, choose it under Pilot on Fly.

## Train on a rented card

For when our own card is off or busy. Modal charges by the second. Write what to train into a batch file like `first-batch.toml`, with two seeds.

```bash
uv run modal setup
cp modal.example.toml my-modal.toml
uv run air65 modal send my-modal.toml first-batch.toml --show
uv run air65 modal send my-modal.toml first-batch.toml
uv run air65 modal fetch my-modal.toml --every 60
```

The first two are only for the first time. `--show` says what it would cost and starts nothing. `fetch` brings the results to the site; leave it on until all are done.

2,500 updates on two tracks take about 33 minutes and cost about $2.
