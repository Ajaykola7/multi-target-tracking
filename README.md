# multi-target-tracking

Following about ten moving targets at once with a sensor that misses some of them and reports things that are not
there. Two ways of deciding which detection belongs to which target, a filter that notices when a target starts to
turn, rules for starting and ending tracks, and scores that count position errors, missed targets, false tracks and
mixed-up identities separately. NumPy, with SciPy only for optimal assignment.

![One scene, and error against clutter and missed detections](docs/overview.png)

## Results

**The task.** A 1 km square is scanned once a second. Targets appear, disappear, fly at 5 to 20 m/s, and now and then turn
at up to 0.25 rad/s for 5 to 15 s. The sensor measures position with 5 m of noise on each axis. Unless stated
otherwise it sees a target with probability 0.9 and adds 20 false detections per scan. Every tracker's settings were
chosen the same way, by trying all combinations (12 to 54) on 40 scenes used for nothing else, and then left alone.

### Usual conditions

Averages over 60 scenes of 100 scans, 8.3 targets at a time:

| Tracker | OSPA error | Missed per scan | False tracks per scan | Position error | Label changes per scene |
|---|---|---|---|---|---|
| Nearest neighbour, one motion model | 11.62 m | 0.99 | 0.57 | 5.92 m | 4.3 |
| Nearest neighbour, IMM | 11.05 m | 0.95 | 0.56 | 5.15 m | 2.8 |
| Probabilistic, one motion model | 9.79 m | 0.78 | 0.22 | 5.74 m | 2.8 |
| **Probabilistic, IMM** | **9.15 m** | **0.75** | **0.21** | **5.00 m** | **2.1** |
| Told the right pairing, IMM | 5.07 m | 0.03 | 0.00 | 5.12 m | 0.3 |

OSPA (Schuhmacher, Vo and Vo, 2008) is one number for everything: position error of matched pairs, with 30 m charged
for each missed target or false track. The last row is not a tracker but a yardstick: it is told which detection came
from which target, so what remains is only the filter's own error. Standard errors of the OSPA figures are about 0.1 m.

### Harder conditions

| OSPA error | No clutter | 50 false per scan | 100 false per scan | Sees 60% of targets |
|---|---|---|---|---|
| Nearest neighbour, IMM | 9.97 m | 16.79 m | 25.24 m | 19.73 m |
| **Probabilistic, IMM** | **6.48 m** | **10.69 m** | **12.29 m** | **14.92 m** |
| Told the right pairing, IMM | 5.14 m | 5.10 m | 5.13 m | 7.68 m |

- **Probabilistic association degrades gently, nearest neighbour does not.** With 100 false detections per scan, nearest
  neighbour reports 16 false tracks per scan, more than there are targets; the probabilistic tracker reports 0.3. Its
  settings come from 20 per scan, and its counting rule ("4 detections in 5 scans") has no notion of clutter, while
  the probabilistic tracker is given the clutter rate and weighs it.
- **Even without clutter the probabilistic tracker wins**: with no false detections to doubt, it reports a new target at
  its first detection instead of waiting for the count.
- **Three motion models beat one** in position error everywhere (5.00 m against 5.74 m in usual conditions), and lose
  fewer identities in turns.
- **Most of what is left is not position error.** The gap to the yardstick is mostly the time taken to be sure that a
  target is real, and that it has gone.
- A scan takes about 2 ms in usual conditions and 18 ms with 100 false detections, in Python.

### Two targets side by side

Two targets come together, fly side by side for 20 s, and separate. Is each one's label still right afterwards? 200
runs per gap:

| Gap | 5 m | 10 m | 20 m | 40 m |
|---|---|---|---|---|
| Nearest neighbour, IMM: labels kept | 48% | 37% | 62% | 83% |
| - swapped | 40% | 48% | 23% | 0% |
| Probabilistic, IMM: labels kept | 60% | 47% | 62% | 96% |
| - swapped | 36% | 50% | 34% | 0% |

(The rest were relabelled or lost.) **When the gap is no larger than twice the noise, neither tracker knows who is
who**: the labels that survive are close to a coin toss, as they must be when position is all the sensor gives. A
tracker that must be right about identity needs either something else to tell targets apart, or a later look back at
the ambiguous stretch (multiple hypothesis tracking), which this project does not do.

## How it works

| File | What it does |
|---|---|
| [`mtt/filters.py`](mtt/filters.py) | Kalman filters for all tracks at once, each with one motion model or three (straight, left turn, right turn) that exchange information as the target's behaviour changes: an interacting multiple model filter (Blom and Bar-Shalom, 1988) |
| [`mtt/trackers.py`](mtt/trackers.py) | The two trackers, and belief propagation for the pairing probabilities |
| [`mtt/scores.py`](mtt/scores.py) | OSPA and GOSPA with their parts, and label changes |
| [`mtt/scenario.py`](mtt/scenario.py) | Targets, sensor and clutter |

**Nearest neighbour** finds the single best one-to-one pairing of tracks and detections each scan, updates each track
with its own detection, confirms a track after enough detections and drops it after enough misses.

**Probabilistic** gives every track a probability that its target exists, and updates it with all nearby detections,
weighted by the chance that each one is its own: joint integrated probabilistic data association, in the form of a
Poisson multi-Bernoulli filter (Williams, 2015). Every detection also starts a possible new target, whose probability
is tiny in clutter and grows with each further detection. The exact pairing probabilities need a sum over every
possible pairing, which explodes with the number of targets. Loopy belief propagation (Williams and Lau, 2014) gets
close in a few passes over a table; the tests compare it with the full sum on small cases.

## Limits

- Simulated data, and the trackers are told the true noise, detection and clutter rates. Real sensors make you
  estimate them, and clutter is rarely spread evenly.
- The sensor gives positions, one per target at most. Radar and lidar give range and angle, or many points per target.
- The turning models use fixed turn rates of 0.15 rad/s; targets turn at 0.05 to 0.25 rad/s.
- Belief propagation is an approximation: on random cases with three tracks and four detections it is within 0.08 of
  the exact probabilities.
- A stronger rival would be multiple hypothesis tracking, which is not here.

## Run it

Python 3.9 or later. No data needed.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 scripts/benchmark.py all        # about 5 minutes on 8 cores; or one of: tune busy pair
python3 scripts/plot.py
```

Results are written to `results/`, the figure to `docs/`.

## Tests

19 tests: turning motion as a true circle; the sensor's noise, detection and clutter rates; one track against the
textbook Kalman filter; the mixture update against the same sum done case by case; honest covariances on targets that
move as the model says; the models' mixing step by hand; the turning model taking over in a turn; pairing probabilities exact for one track, close to
the full sum for several, and right with nothing to pair; starting and ending rules; existence rising and falling;
the probabilistic tracker ahead in clutter; OSPA and GOSPA on cases worked out by hand; label changes.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE).
