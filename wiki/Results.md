## The standard pilot

**wild26**, since 26 December 2026. In the rougher simulator 96.1 % of its drones flew ten clean laps.

|  | Ten clean laps | Best three laps | Best human |
| --- | --- | --- | --- |
| Track 1 | 99.4 % | 9.41 s | 10.67 s |
| Track 2 | 96.5 % | 10.55 s | 12.47 s |
| Track 3 | 95.7 % | 11.24 s | 15.17 s |
| Track 4 | 91.5 % | 12.96 s | 15.02 s |
| Track 5 | 97.7 % | 11.73 s | 14.40 s |

> [!IMPORTANT]
> All results in this wiki are from the simulator. The human's times are real ones.

Pilots on the site has every pilot that was tested. Its numbers differ a little from these, as each test throws its own dice:

![Pilots: each with its tests and whether it is better than the one before, the standard pilot, and a graph of speed against clean flights](pictures/pilots.png)

## What we tried

| Change | What came of it | Keep |
| --- | --- | --- |
| A price for being near pipes | Steadier and quicker. The best single change so far | Yes |
| A dearer crash, more starts from the floor | Track 2 from 87 to 92 % clean | Yes |
| A price for missed gates | Aimed at most of the flights lost on Track 3 | Yes |
| The guard's rule | Half as many get lost beside the mark. A little worse on Track 3 at first | Yes |
| Practising a hard track twice | Better with Tracks 3 and 4 both, worse with 3 alone | Yes |
| Telling it about its own drone | Up to a second quicker, a little less safe | Yes |
| Less chance in the second half | Quicker, but 86 instead of 92 % clean | No |
| A speed limit of 5 m/s | Slower, and fewer finished | No |
| A motor up to 20 % weaker | Worse, also with good motors | No |
| A crash at twice the price again | No gain, and worse on Track 2 | No |
| Half as many updates | Rougher flying | No |
| 2,000 made-up tracks | Flies tracks it never saw, but the known ones worse | Not for racing |

## What matters on a real drone

We gave simulated drones one fault at a time, to see what a pilot can bear:

| Fault | What it costs |
| --- | --- |
| Camera angle 2° wrong | About one flight in six |
| Joints 3 cm off the plan | 2 or 3 more flights in 100 |
| Put down 10 cm off the mark | Nothing: 50 of 50 landed |
| Put down 25 cm off | 8 of 50 lost or crashed, 9 stayed down |
| The wrong flight controller settings | Up to half of all flights |

So measure the camera's angle and read out the settings before anything else.

## The slow pilot

**slow3** flies 3 m/s and is meant for the first real flights round `box`, `orbit` and `clover`. 97.6 % flew ten clean laps. Put down on its mark, 95 to 99 % landed. One that flies 5 m/s landed 87 to 95 %.
