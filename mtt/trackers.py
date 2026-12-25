"""Two trackers on the same filters.

Nearest: every scan, the single best one-to-one pairing of tracks and detections (global nearest neighbour), with
the classic counting rules for starting and ending tracks.

Probabilistic: every track is updated with all nearby detections, weighted by the chance that each is its own, and
carries the probability that its target exists at all (joint integrated probabilistic data association; written here
as a Poisson multi-Bernoulli filter, Williams 2015). The pairing probabilities come from loopy belief propagation
(Williams and Lau, 2014), which handles hundreds of tracks and detections in milliseconds.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import filters


def pairing_probabilities(ratio, iterations=200, tolerance=1e-6):
    """ratio (n, z): how much more likely detection j is under "it came from track i" than under "it is new or false",
    relative to track i being missed. At most one detection per track and one track per detection.

    Returns (probability (n, z) that i produced j, missed (n,), fresh (z,): the chance that no track produced j).
    """
    ratio = np.asarray(ratio, float)
    n, z = ratio.shape
    to_track = np.ones((n, z))
    for _ in range(iterations):
        weighted = ratio * to_track
        to_detection = ratio / (1 + weighted.sum(1, keepdims=True) - weighted)
        updated = 1 / (1 + to_detection.sum(0, keepdims=True) - to_detection)
        change = np.abs(updated - to_track).max() if n and z else 0.0
        to_track = updated
        if change < tolerance:
            break
    weighted = ratio * to_track
    missed = 1 / (1 + weighted.sum(1))
    to_detection = ratio / (1 + weighted.sum(1, keepdims=True) - weighted)
    return weighted * missed[:, None], missed, 1 / (1 + to_detection.sum(0))


class _Tracker:
    def __init__(self, sensor, models):
        self.sensor, self.models = sensor, models
        self.bank = filters.begin(np.zeros((0, 2)), models, sensor.noise)
        self.label = np.zeros(0, int)
        self.next_label = 0

    def _new_labels(self, count):
        self.next_label += count
        return np.arange(self.next_label - count, self.next_label)


class Nearest(_Tracker):
    """confirm: detections needed in the first `window` scans; drop: misses in a row that end a confirmed track."""

    def __init__(self, sensor, models, confirm=3, window=4, drop=4):
        super().__init__(sensor, models)
        self.confirm, self.window, self.drop = confirm, window, drop
        self.age, self.hits, self.misses, self.confirmed = (np.zeros(0, t) for t in (int, int, int, bool))

    def scan(self, points):
        points = np.asarray(points, float).reshape(-1, 2)
        s = self.sensor
        bank = filters.predict(self.bank, self.models)
        found = filters.match(bank, points, s.noise)
        chosen, free = np.full(len(bank), -1), np.ones(len(points), bool)
        with np.errstate(divide="ignore"):
            gain = np.log(s.detection * found.likelihood) - np.log((1 - s.detection) * max(s.clutter_density, 1e-9))
        for group in (np.flatnonzero(self.confirmed), np.flatnonzero(~self.confirmed)):          # confirmed tracks choose first
            columns = np.flatnonzero(free)
            table = np.maximum(gain[np.ix_(group, columns)], 0.0)
            for r, c in zip(*linear_sum_assignment(-table)):
                if table[r, c] > 0:
                    chosen[group[r]], free[columns[c]] = columns[c], False
        hit = chosen >= 0
        probability = np.zeros((len(bank), len(points)))
        probability[np.flatnonzero(hit), chosen[hit]] = 1.0
        bank = filters.update(bank, found, probability, 1.0 - hit)
        self.age, self.hits, self.misses = self.age + 1, self.hits + hit, np.where(hit, 0, self.misses + 1)
        self.confirmed = self.confirmed | (self.hits >= self.confirm)
        keep = np.where(self.confirmed, self.misses < self.drop, (self.age < self.window) & (self.hits + self.window - self.age >= self.confirm))
        fresh = points[free]
        self.bank = bank.pick(keep).join(filters.begin(fresh, self.models, s.noise))
        self.label = np.concatenate([self.label[keep], self._new_labels(len(fresh))])
        ones = np.ones(len(fresh), int)
        self.age, self.hits, self.misses = (np.concatenate([a[keep], b]) for a, b in ((self.age, ones), (self.hits, ones), (self.misses, 0 * ones)))
        self.confirmed = np.concatenate([self.confirmed[keep], np.zeros(len(fresh), bool)])
        return self.report(self.confirmed)

    def report(self, which):
        mean, cov = self.bank.pick(which).summary()
        return self.label[which], mean, cov


class Probabilistic(_Tracker):
    """births: new targets expected per scan; survival: chance that a target is still there one scan later."""

    def __init__(self, sensor, models, births=0.15, survival=0.99, report_above=0.5, forget_below=1e-3):
        super().__init__(sensor, models)
        self.births, self.survival, self.report_above, self.forget_below = births, survival, report_above, forget_below
        self.exists = np.zeros(0)

    def scan(self, points):
        points = np.asarray(points, float).reshape(-1, 2)
        s, Pd = self.sensor, self.sensor.detection
        bank, r = filters.predict(self.bank, self.models), self.survival * self.exists
        found = filters.match(bank, points, s.noise)
        unseen = self.births / s.size ** 2                                       # density of targets not seen yet
        background = s.clutter_density + Pd * unseen
        ratio = r[:, None] * Pd * found.likelihood / ((1 - r * Pd)[:, None] * background)
        probability, missed, fresh = pairing_probabilities(ratio)
        silent = r * (1 - Pd) / (1 - r * Pd)                                     # chance it exists, given that it was missed
        bank = filters.update(bank, found, probability, missed * silent)
        r = probability.sum(1) + missed * silent
        born = fresh * Pd * unseen / background
        keep, start = r > self.forget_below, born > self.forget_below
        self.bank = bank.pick(keep).join(filters.begin(points[start], self.models, s.noise))
        self.exists = np.minimum(np.concatenate([r[keep], born[start]]), 1 - 1e-9)
        self.label = np.concatenate([self.label[keep], self._new_labels(int(start.sum()))])
        which = self.exists > self.report_above
        mean, cov = self.bank.pick(which).summary()
        return self.label[which], mean, cov


class Told(_Tracker):
    """Not a real tracker: it is told which detection came from which target, and when targets come and go. No tracker
    using the same filter can be expected to do better."""

    def scan(self, points, source, alive):
        points, alive = np.asarray(points, float).reshape(-1, 2), np.asarray(alive)
        bank = filters.predict(self.bank, self.models)
        keep = np.isin(self.label, alive)
        bank, self.label = bank.pick(keep), self.label[keep]
        found = filters.match(bank, points, self.sensor.noise, gate=np.inf)
        probability = (self.label[:, None] == source[None, :]).astype(float)
        self.bank = filters.update(bank, found, probability, 1 - probability.sum(1))
        new = np.flatnonzero((source >= 0) & ~np.isin(source, self.label))
        self.bank = self.bank.join(filters.begin(points[new], self.models, self.sensor.noise))
        self.label = np.concatenate([self.label, source[new]])
        mean, cov = self.bank.summary()
        return self.label, mean, cov
