"""The figure in the README.

    python3 scripts/plot.py        (after scripts/benchmark.py all)
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from benchmark import BEST, CLUTTER, DETECTION, NAMES, SETTINGS, USUAL, make  # noqa: E402
from mtt import scenario  # noqa: E402

COLOURS = dict(zip((*NAMES, BEST), ("#f28b82", "#d93025", "#8ab4f8", "#1a73e8", "#9aa0a6")))


def main():
    figure, (area, clutter, detection) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    scene = scenario.busy_scene(USUAL, np.random.default_rng([1, 3]))
    tracker, tracks = make(NAMES[3], USUAL, json.loads(SETTINGS.read_text())[NAMES[3]]["settings"]), {}
    for k, (points, source) in enumerate(scene.scans):
        area.plot(*points[source < 0].T, ".", color="#dadce0", ms=2, zorder=0)
        labels, mean, _ = tracker.scan(points)
        for label, x in zip(labels, mean):
            tracks.setdefault(int(label), []).append((k, *x[:2]))
    for target in range(scene.states.shape[1]):
        area.plot(scene.states[:, target, 0], scene.states[:, target, 1], color="black", lw=4, alpha=0.18, zorder=1)
    for i, rows in enumerate(tracks.values()):
        rows = np.array(rows)
        area.plot(rows[:, 1], rows[:, 2], lw=1.3, color=plt.cm.tab20(i % 20), zorder=2)
        area.plot(*rows[-1, 1:], "o", ms=3, color=plt.cm.tab20(i % 20), zorder=2)
    area.set_xlim(0, USUAL.size)
    area.set_ylim(0, USUAL.size)
    area.set_aspect("equal")
    area.set_title("100 scans: truth (grey), tracks (colour), false detections (dots)", fontsize=10)
    area.set_xlabel("m")
    results = json.loads((ROOT / "results/busy.json").read_text())
    for axis, values, key, label in ((clutter, CLUTTER, "clutter {}, detection 0.9", "false detections per scan"),
                                     (detection, DETECTION, "clutter 20, detection {}", "chance of detecting a target")):
        for name, colour in COLOURS.items():
            axis.plot(values, [results[key.format(v)][name]["ospa"] for v in values], "o--" if name == BEST else "o-", ms=4, color=colour, label=name)
        axis.set_xlabel(label)
        axis.set_ylabel("OSPA error (m), lower is better")
        axis.set_ylim(0, 27)
        axis.grid(alpha=0.3)
    clutter.set_title("More clutter")
    detection.set_title("Fewer or more missed detections")
    clutter.legend(fontsize=8)
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/overview.png", dpi=125, bbox_inches="tight", metadata={"Software": None})
    print("wrote docs/overview.png")


if __name__ == "__main__":
    main()
