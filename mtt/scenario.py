"""Simulated truth and detections: targets that come, go and turn, seen by an imperfect position sensor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sensor:
    detection: float = 0.9           # chance that a target is seen in a scan
    clutter: float = 20.0            # false detections per scan, on average, spread evenly over the area
    noise: float = 5.0               # m, standard deviation on each axis
    size: float = 1000.0             # m, side of the square it watches
    interval: float = 1.0            # s between scans

    @property
    def clutter_density(self):
        return self.clutter / self.size ** 2

    def scan(self, positions, rng):
        """Detections of the targets at these positions, plus clutter, in random order. Also returns, for each
        detection, the index of the target it came from (-1 for clutter), for scoring only."""
        positions = np.asarray(positions, float).reshape(-1, 2)
        seen = np.flatnonzero(rng.random(len(positions)) < self.detection)
        false = rng.uniform(0, self.size, (rng.poisson(self.clutter), 2))
        points = np.concatenate([positions[seen] + rng.normal(0, self.noise, (len(seen), 2)), false])
        source = np.concatenate([seen, np.full(len(false), -1)])
        order = rng.permutation(len(points))
        return points[order], source[order]


@dataclass
class Scene:
    states: np.ndarray               # (scans, targets, 4): x, y, vx, vy; nan while a target does not exist
    scans: list                      # one (points, source) pair per scan

    def alive(self, k):
        return np.flatnonzero(~np.isnan(self.states[k, :, 0]))


def step(states, turn, dt):
    """Move (n, 4) states for dt while turning at `turn` rad/s (n,)."""
    x, y, vx, vy = states.T
    w = np.where(np.abs(turn) < 1e-9, 1e-9, turn)
    s, c = np.sin(w * dt), np.cos(w * dt)
    return np.stack([x + (s * vx - (1 - c) * vy) / w, y + ((1 - c) * vx + s * vy) / w, c * vx - s * vy, s * vx + c * vy], 1)


def busy_scene(sensor, rng, scans=100, start=10, births=0.15, death=0.005, speed=(5.0, 20.0), turning=0.25):
    """About ten targets at a time. Each flies straight, and now and then turns at 0.05 to 0.25 rad/s for 5 to 15 s;
    turning is roughly the share of time spent in turns. Targets that leave the area are gone."""
    size, dt = sensor.size, sensor.interval

    def new(count, edge):
        at = rng.uniform(0.05 * size, 0.95 * size, (count, 2))
        heading, v = rng.uniform(0, 2 * np.pi, count), rng.uniform(*speed, count)
        return np.column_stack([at, v * np.cos(heading), v * np.sin(heading)])

    states, turn, left = new(start, False), np.zeros(start), np.zeros(start)
    record, active = [], np.ones(start, bool)
    for _ in range(scans):
        row = states.copy()
        row[~active] = np.nan
        record.append(row)
        states = step(states, turn, dt)
        left -= dt
        idle = left <= 0
        turn[idle] = 0.0
        begin = idle & (rng.random(len(turn)) < turning / (1 - turning) / 10.0 * dt)
        turn[begin] = rng.choice([-1, 1], begin.sum()) * rng.uniform(0.05, 0.25, begin.sum())
        left[begin] = rng.uniform(5, 15, begin.sum())
        active &= np.all((states[:, :2] > 0) & (states[:, :2] < size), 1) & (rng.random(len(turn)) >= death)
        count = rng.poisson(births)
        states, turn, left, active = (np.concatenate([a, b]) for a, b in zip((states, turn, left, active), (new(count, True), np.zeros(count), np.zeros(count), np.ones(count, bool))))
    full = np.full((scans, len(states), 4), np.nan)
    for k, row in enumerate(record):
        full[k, :len(row)] = row
    scene = Scene(full, [])
    for k in range(scans):
        alive = scene.alive(k)
        points, source = sensor.scan(full[k, alive, :2], rng)
        scene.scans.append((points, np.where(source >= 0, np.append(alive, -1)[source], -1)))      # each target's own number
    return scene


def close_pair(sensor, rng, gap, scans=60, speed=12.0):
    """Two targets that come together, fly side by side `gap` metres apart for 20 s, and separate again."""
    t = np.arange(scans) * sensor.interval
    middle = scans * sensor.interval / 2
    # half the distance between them: gap/2 in the middle 20 s, opening at 4 m/s outside it
    half = gap / 2 + 4.0 * np.maximum(np.abs(t - middle) - 10.0, 0.0)
    rate = np.gradient(half, sensor.interval)
    x = 100 + speed * t
    states = np.stack([np.stack([x, 500 + side * half, np.full(scans, speed), side * rate], 1) for side in (1, -1)], 1)
    return Scene(states, [sensor.scan(states[k, :, :2], rng) for k in range(scans)])
