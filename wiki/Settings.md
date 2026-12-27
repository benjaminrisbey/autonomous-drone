## Which one to change

Change one at a time, or you won't know which one did it. Runs shows what a run was told, with a yellow mark where it differs from the runs like it:

![wild26 in Now: its tests and curves, and on the right whether it is better and what it was told](pictures/a-run.png)

| What you see | Try |
| --- | --- |
| It flies past gates | `--missed -15` |
| It clips pipes | `--close -10`, then `-20` |
| It is weak on one track | Name that track twice in `--circuits` |
| It loses its way after take-off | `--start-off 1 90` and `--standing 0.3` |
| Its motors stop because it is lost | `--guarded` |
| Good in the simulator, worse in the rougher one | `--weak-motor 0.15 --freezes 0.2` |
| It crashes in many different places | `--crash -15` |
| Too fast for a first real flight | `--pace 3` |
| It stopped getting better | Another setting. More updates alone didn't help |
| You measured your drone | `--tune my-drone.toml`, and `--camera-deg` with its angle |

## What it practises on

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--circuits` | `track1 track2 track3 track4 track5` | `track1 track2 track3 track3 track4 track4 track5` | The tracks. One that is named twice gets twice the practice. | To help a weak track. Name all the hard ones: with only Track 3 twice, **wild21** got worse on Tracks 3 and 4. |
| `--random` | `0` | `0` | Adds so many made-up tracks. | For tracks it has never seen. With 2,000 hard ones **wildcam** got round 653 of 1,000 of them, but was worse on Tracks 1 and 2. |
| `--hard` | off | off | Makes the made-up tracks as tight as real ones. | Together with `--random`. |

## How long, and how many

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--updates` | `3000` | `2500` | How long it trains. | 3,000 from nothing, 1,500 to 2,500 to go on. Half as many wasn't enough: 96.8 instead of 98.3 % on Track 1. |
| `--drones` | `16384` | `32768` | How many practise at once. | Leave it at 32,768. Half as many still take 62 % of the time. Fewer only if the card's memory is full. |
| `--carry-on` |  | `runs/latest/pipes.pt` | The pilot it goes on from. Without it, it starts from nothing. | Nearly always. It saves the longest part. |
| `--seed` | `0` | `0` | Which dice are thrown. | To see whether a result was luck: the same training with 0 and with 1. |

## What it is paid for

A price is a negative number: the further from zero, the more it is avoided. Too high, and the pilot gets timid or worse elsewhere.

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--crash` | `-5` | `-15` | The price of a crash. | For a steadier pilot. -15, with `--standing 0.3`, took Track 2 from 87 to 92 %. Twice as much brought nothing more, in two tries. |
| `--close` | `0` | `-20` | The price of a metre right beside a pipe. It fades to nothing at 12 cm. | When it clips pipes. -10 took Track 1 from 91.4 to 98.4 % in the rougher simulator, and was quicker too. -20 was better on some tracks and worse on Track 3. |
| `--missed` | `0` | `-15` | The price of flying past a gate. The flight then ends. | When it misses gates. Of 157 flights that **wild21** lost on Track 3, 135 had missed one. |
| `--guarded` | off | on | Ends a flight that has been lost for half a second, as the real drone's guard does. It costs the price of `--missed`. | For any pilot that is to fly the real drone. Fewer got lost when put down beside the mark: 25 instead of 54 of about 400. |
| `--pace` |  |  | Flying faster than this costs points, in metres a second. | 3 for first flights. It is no cure for crashes: with 5, **wild27** was slower and finished less, 91.9 instead of 96.1 %. It also practised Tracks 3 and 4 less. |
| `--unsure` | `0` | `0` | The price of not knowing where it is, for each metre and second. | We saw no clear gain. |
| `--discount` | `0.99` | `0.99` | How far ahead it thinks. Closer to 1 is further. | Leave it. |

## How it practises

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--standing` | `0.1` | `0.3` | The share of flights that start from the floor. The others start on the way. | 0.3 for a pilot that is to race: every race starts from the floor. |
| `--start-off` | `0 0` | `1 90` | How far from its mark it may stand, in metres, and how far turned, in degrees. | Always for the real drone, as no hand puts it down exactly. **wild10** never practised it, and from 50 cm off lost 24 to 47 of 100 flights. |
| `--waits` | `0` | `0` | How long a drone on the floor may be kept there first, in seconds. | For the real drone, about `0.6`: it looks where it stands before it takes off, and is then surer of its place than one that starts at once. **tougher-all-s0** never practised that, and crashed in 164 of 4,000 simulated take-offs on Track 2. Not tried in a training yet as it is now: in the first two it also learnt from moves that it had chosen but not made while it was kept there, and **waits-all-s0** then crashed on the floor in most take-offs that began turned. |
| `--entropy` | `0.01` | `0.003` | How much it tries out. | 0.01 from nothing. 0.003 to go on from a good pilot, or it forgets what it knew. |
| `--last-spread` | `1` | `1` | How much chance is left in its sticks in the second half. | 0.1 makes it quicker and less safe: 9.78 instead of 9.91 s on Track 2, but 86 instead of 92 % clean. |

## What it knows

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--by-camera` | off | on | It only knows what its camera sees. Without it, it is told where it is. | Always, but for the first of two trainings [from nothing](Training#start-from-nothing). |
| `--know-itself` | off | on | It is told how strong and how late its own drone is, as found out in flight. | For speed: three laps of Track 1 took 8.76 instead of 9.45 s. |
| `--look-ahead` | off | off | It is told where it will be once its sticks take effect. | In the first training [from nothing](Training#start-from-nothing). A pilot that is gone on from keeps it. Without it, an early one finished only a third of its flights. |
| `--remember` | `8` |  | How many of its last stick movements it knows. | Up to 12 if your video is very late. A pilot that is gone on from keeps its own number. |

## The drone it learns on

These should be like your real drone. A pilot flies badly on a drone it doesn't know. Where you haven't measured, give a range: then it learns to cope with all of it.

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--tune` | `simulator` | `air65-ii-racing` | The settings of the flight controller: a name, or a file. | As soon as you have [measured the drone](Flying#learn-from-the-flight): `my-drone.toml`. With the wrong ones only 44 of 80 flights landed. |
| `--camera-deg` | `32` | `35` | How far up the camera looks, in degrees. | To the angle of your camera. Measure it to one degree: two degrees wrong lose one flight in six. Of 25, 32, 35 and 45°, 35 was best. |
| `--camera-off` | `0.5` | `0.5` | How wrong that angle may be. | Higher if you couldn't measure it well. |
| `--video` | `2 4` | `4 8` | The least and most that the video is late, in frames of 10 ms. | To what a hover shows. Ours is 40 to 80 ms. |
| `--sticks` | `1 2` | `1 3` | The same for the sticks. | Together with `--video`. |
| `--measured-to` |  | `1` | How exactly the delay is known, in frames. | 1 once you have measured it. A drone that is 15 ms later than thought often gets lost at take-off. |
| `--weak-motor` | `0` | `0.15` | One motor may be weaker by up to this share. | Keep 0.15. With 0.2, **wild30** was worse with good motors too: 92 instead of 95 % finished. It also had Track 3 twice, so not all of that is the motor. |
| `--freezes` | `0` | `0.2` | How often the video freezes, in times a second. | Keep 0.2, which is once in five seconds. |
| `--joints-off` | `0.01` | `0.01` | How far the pipes' joints are from the plan, in metres. | To what a tape says. With 3 cm, 95 instead of 98 of 100 landed on Track 1. |
| `--exact` | off | off | A perfect drone, without delays or errors. | Only to find out how quick a track can be flown. |

## Files and tests

| Setting | Usual | Ours | What it does | When to change it |
| --- | --- | --- | --- | --- |
| `--out` | `runs/circuit.pt` | `runs/mine.pt` | Where the pilot is saved. | A new name each time. It won't write over an earlier training. |
| `--resume` | off | on | Goes on after a stop. | Always. It does no harm the first time. |
| `--rival` |  |  | The log of an earlier training. It ends early if it does much worse than that one. | To save time when you try many things. |
| `--test` |  |  | Trains nothing and only tests this pilot. | To test an old pilot in new conditions: [how](Training#is-it-better-than-the-old-one). |
| `--draw` | off | off | Tests with drawn pictures and the real joint detector, 64 drones. | Before a pilot flies the real drone. It is slow, and the closest to the real thing. |
| `--rooms` |  |  | Draws real rooms behind the track, from a file. | Together with `--draw`. |
