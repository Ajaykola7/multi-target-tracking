"""Every number in the README.

    python3 scripts/benchmark.py tune          choose each tracker's settings on 40 scenes used for nothing else
    python3 scripts/benchmark.py busy          about ten targets, with more and more clutter and missed detections
    python3 scripts/benchmark.py pair          two targets flying side by side: are they still told apart afterwards?
    python3 scripts/benchmark.py all
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtt import filters, scenario, scores, trackers  # noqa: E402

USUAL = scenario.Sensor()
SETTINGS = ROOT / "results/tune.json"
NAMES = ("Nearest neighbour, one motion model", "Nearest neighbour, IMM", "Probabilistic, one motion model", "Probabilistic, IMM")
BEST = "Told the right pairing, IMM"


def make(name, sensor, settings):
    models = filters.turning(calm=settings["calm"]) if name.endswith("IMM") else filters.straight(settings["acceleration"])
    if name.startswith("Nearest"):
        return trackers.Nearest(sensor, models, *settings["confirm"], drop=settings["drop"])
    return trackers.Probabilistic(sensor, models, report_above=settings["report_above"])


def follow(tracker, scene):
    """Run a tracker through a scene and score every scan."""
    identities, total = scores.Identities(), {k: [] for k in ("ospa", "gospa", "missed", "false", "targets")}
    squares, begin, spent = [], None, 0.0
    for k, (points, source) in enumerate(scene.scans):
        alive = scene.alive(k)
        begin = time.perf_counter()
        labels, mean, _ = tracker.scan(points, source, alive) if isinstance(tracker, trackers.Told) else tracker.scan(points)
        spent += time.perf_counter() - begin
        result = scores.compare(scene.states[k, alive, :2], mean[:, :2])
        identities.add(result.pairs, alive, labels)
        squares.append(result.distances ** 2)
        for key, value in (("ospa", result.ospa), ("gospa", result.gospa), ("missed", result.missed), ("false", result.false), ("targets", len(alive))):
            total[key].append(value)
    out = {k: float(np.mean(v)) for k, v in total.items()}
    squares = np.concatenate(squares)
    return {**out, "square_sum": float(squares.sum()), "matched": len(squares), "switches": identities.switches, "ms_per_scan": 1e3 * spent / len(scene.scans)}


def average(rows):
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("ospa", "gospa", "missed", "false", "targets", "switches", "ms_per_scan")}
    out["error"] = float(np.sqrt(sum(r["square_sum"] for r in rows) / sum(r["matched"] for r in rows)))
    out["ospa_standard_error"] = float(np.std([r["ospa"] for r in rows]) / np.sqrt(len(rows)))
    return out


# --- tuning ---------------------------------------------------------------------------------------------------------

def options(name):
    motion = [{"calm": c} for c in (0.15, 0.3, 0.6)] if name.endswith("IMM") else [{"acceleration": a} for a in (0.75, 1.5, 2.5)]
    if name.startswith("Nearest"):
        rules = [{"confirm": c, "drop": d} for c in ((3, 4), (4, 5), (4, 6), (5, 6), (5, 7), (6, 8)) for d in (3, 4, 6)]
    else:
        rules = [{"report_above": r} for r in (0.3, 0.5, 0.7, 0.9)]
    return [{**a, **b} for a, b in itertools.product(motion, rules)]


def try_settings(job):
    name, settings = job
    rows = [follow(make(name, USUAL, settings), scenario.busy_scene(USUAL, np.random.default_rng([9, seed]))) for seed in range(40)]
    return name, settings, average(rows)["ospa"]


def tune(pool):
    tried = pool.map(try_settings, [(name, s) for name in NAMES for s in options(name)], chunksize=1)
    out = {}
    for name in NAMES:
        mine = sorted((t for t in tried if t[0] == name), key=lambda t: t[2])
        out[name] = {"settings": mine[0][1], "ospa": mine[0][2], "tried": len(mine), "worst": mine[-1][2]}
        print(name, out[name], flush=True)
    return out


# --- busy scenes ----------------------------------------------------------------------------------------------------

CLUTTER, DETECTION = (0, 10, 20, 50, 100), (0.6, 0.7, 0.8, 0.9, 0.98)


def busy_once(job):
    clutter, detection, seed, chosen = job
    sensor = scenario.Sensor(clutter=clutter, detection=detection)
    scene = scenario.busy_scene(sensor, np.random.default_rng([1, seed]))
    out = {name: follow(make(name, sensor, chosen[name]["settings"]), scene) for name in NAMES}
    out[BEST] = follow(trackers.Told(sensor, filters.turning(calm=chosen[NAMES[3]]["settings"]["calm"])), scene)
    return clutter, detection, out


def busy(pool, scenes=60):
    chosen = json.loads(SETTINGS.read_text())
    cases = sorted({(c, 0.9) for c in CLUTTER} | {(20, d) for d in DETECTION})
    rows = pool.map(busy_once, [(c, d, seed, chosen) for c, d in cases for seed in range(scenes)], chunksize=5)
    out = {}
    for case in cases:
        mine = [r for c, d, r in rows if (c, d) == case]
        key = f"clutter {case[0]}, detection {case[1]}"
        out[key] = {name: average([r[name] for r in mine]) for name in mine[0]}
        print(f"-- {key} ({out[key][BEST]['targets']:.1f} targets)")
        for name, r in out[key].items():
            print(f"   {name}: OSPA {r['ospa']:.2f} m (+-{r['ospa_standard_error']:.2f}), missed {r['missed']:.2f}, false {r['false']:.2f}, error {r['error']:.2f} m, "
                  f"label changes {r['switches']:.2f} per scene, {r['ms_per_scan']:.1f} ms", flush=True)
    return out


# --- a close pair ---------------------------------------------------------------------------------------------------

GAPS = (5, 10, 20, 40)


def pair_once(job):
    gap, seed, chosen = job
    scene = scenario.close_pair(USUAL, np.random.default_rng([2, seed]), gap)
    out = {}
    for name in NAMES:
        tracker, owner, apart = make(name, USUAL, chosen[name]["settings"]), {}, []
        for k, (points, _) in enumerate(scene.scans):
            labels, mean, _ = tracker.scan(points)
            result = scores.compare(scene.states[k, :, :2], mean[:, :2])
            owner[k] = {int(i): int(labels[j]) for i, j in result.pairs}
            if 25 <= k <= 35 and len(result.pairs) == 2:
                a, b = mean[result.pairs[:, 1], :2]
                apart.append(np.linalg.norm(a - b))
        before, after = owner[15], owner[len(scene.scans) - 1]
        if len(before) < 2 or len(after) < 2:
            fate = "lost"
        elif before == after:
            fate = "kept"
        elif before[0] == after[1] and before[1] == after[0]:
            fate = "swapped"
        else:
            fate = "relabelled"
        out[name] = {"fate": fate, "apart": float(np.mean(apart)) if apart else None}
    return gap, out


def pair(pool, runs=200):
    chosen = json.loads(SETTINGS.read_text())
    rows = pool.map(pair_once, [(gap, seed, chosen) for gap in GAPS for seed in range(runs)], chunksize=10)
    out = {}
    for gap in GAPS:
        out[str(gap)] = {}
        for name in NAMES:
            mine = [r[name] for g, r in rows if g == gap]
            apart = [r["apart"] for r in mine if r["apart"] is not None]
            out[str(gap)][name] = {**{f: float(np.mean([r["fate"] == f for r in mine])) for f in ("kept", "swapped", "relabelled", "lost")},
                                   "apart": float(np.mean(apart)) if apart else None}
            print(f"gap {gap} m, {name}:", {k: round(v, 3) for k, v in out[str(gap)][name].items()}, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = {"tune": tune, "busy": busy, "pair": pair}
    parser.add_argument("what", choices=[*jobs, "all"])
    parser.add_argument("--processes", type=int, default=8)
    arguments = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    with Pool(arguments.processes) as pool:
        for name in (jobs if arguments.what == "all" else [arguments.what]):
            begin = time.time()
            result = jobs[name](pool)
            (ROOT / f"results/{name}.json").write_text(json.dumps(result, indent=1) + "\n")
            print(f"[{name}: {time.time() - begin:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
