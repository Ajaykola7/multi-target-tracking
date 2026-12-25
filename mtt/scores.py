"""How far a set of tracks is from the set of true targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Score:
    ospa: float                      # m: one number for position errors, missed targets and false tracks together
    gospa: float
    missed: int
    false: int
    distances: np.ndarray            # m, for the matched pairs
    pairs: np.ndarray                # (matched, 2): (target index, track index)


def compare(truth, tracks, cutoff=30.0, power=2):
    """OSPA (Schuhmacher, Vo and Vo, 2008) and GOSPA (Rahmathullah, Garcia-Fernandez and Svensson, 2017).

    Both pair targets and tracks as well as possible; anything further apart than the cutoff counts as a missed
    target and a false track. OSPA averages over the larger set; GOSPA adds up, half the cutoff cost for each miss
    and each false track, so it can be split into its three parts.
    """
    truth, tracks = np.asarray(truth, float).reshape(-1, 2), np.asarray(tracks, float).reshape(-1, 2)
    n, m = len(truth), len(tracks)
    distance = np.linalg.norm(truth[:, None] - tracks[None], axis=-1)
    cost = np.minimum(distance, cutoff) ** power
    rows, columns = linear_sum_assignment(cost)
    close = distance[rows, columns] < cutoff
    pairs = np.stack([rows[close], columns[close]], 1)
    d = distance[pairs[:, 0], pairs[:, 1]]
    larger = max(n, m)
    ospa = ((cost[rows, columns].sum() + cutoff ** power * (larger - min(n, m))) / larger) ** (1 / power) if larger else 0.0
    gospa = (np.sum(d ** power) + cutoff ** power / 2 * (n + m - 2 * len(d))) ** (1 / power)
    return Score(float(ospa), float(gospa), n - len(d), m - len(d), d, pairs)


class Identities:
    """Counts how often the track following a target changes its label."""

    def __init__(self):
        self.last, self.switches = {}, 0

    def add(self, pairs, targets, labels):
        for i, j in pairs:
            target, label = int(targets[i]), int(labels[j])
            self.switches += target in self.last and self.last[target] != label
            self.last[target] = label
