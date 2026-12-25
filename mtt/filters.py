"""Kalman filters for many tracks at once, each with one or several motion models (an interacting multiple model
filter, IMM, Blom and Bar-Shalom 1988).

A bank of n tracks with m models: means (n, m, 4), covariances (n, m, 4, 4), model weights (n, m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

H = np.eye(2, 4)                       # the sensor sees position only


def motion(turn, acceleration, dt):
    """(F, Q) for flight at a fixed turn rate (0 for straight), with random accelerations of this size (m/s^2)."""
    if abs(turn) < 1e-12:
        F = np.eye(4) + dt * np.eye(4, k=2)
    else:
        s, c = np.sin(turn * dt), np.cos(turn * dt)
        F = np.array([[1, 0, s / turn, -(1 - c) / turn], [0, 1, (1 - c) / turn, s / turn], [0, 0, c, -s], [0, 0, s, c]])
    G = np.vstack([0.5 * dt ** 2 * np.eye(2), dt * np.eye(2)])
    return F, acceleration ** 2 * G @ G.T


@dataclass(frozen=True)
class Models:
    F: np.ndarray                      # (m, 4, 4)
    Q: np.ndarray                      # (m, 4, 4)
    switch: np.ndarray                 # (m, m): chance of going from model a (row) to model b (column) in one scan

    @property
    def start(self):
        """Long-run share of each model."""
        values, vectors = np.linalg.eig(self.switch.T)
        v = np.real(vectors[:, np.argmax(np.real(values))])
        return v / v.sum()


def straight(acceleration=1.5, dt=1.0):
    """One model: nearly straight flight, with enough random acceleration to survive turns."""
    F, Q = motion(0.0, acceleration, dt)
    return Models(F[None], Q[None], np.ones((1, 1)))


def turning(calm=0.3, rate=0.15, busy=0.8, dt=1.0, stay=(0.95, 0.88)):
    """Three models: straight, turning left, turning right."""
    parts = [motion(0.0, calm, dt), motion(rate, busy, dt), motion(-rate, busy, dt)]
    a, b = stay
    switch = np.array([[a, (1 - a) / 2, (1 - a) / 2], [0.8 * (1 - b), b, 0.2 * (1 - b)], [0.8 * (1 - b), 0.2 * (1 - b), b]])
    return Models(np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]), switch)


@dataclass
class Bank:
    mean: np.ndarray
    cov: np.ndarray
    weight: np.ndarray

    def __len__(self):
        return len(self.mean)

    def pick(self, index):
        return Bank(self.mean[index], self.cov[index], self.weight[index])

    def join(self, other):
        return Bank(*(np.concatenate([getattr(self, k), getattr(other, k)]) for k in ("mean", "cov", "weight")))

    def summary(self):
        """One mean and covariance per track, over its models."""
        return collapse(self.mean, self.cov, self.weight, 1)


def collapse(mean, cov, weight, axis):
    """Replace a mixture along `axis` by one Gaussian with the same mean and covariance."""
    w = weight / np.maximum(weight.sum(axis, keepdims=True), 1e-300)
    centre = np.sum(w[..., None] * mean, axis, keepdims=True)
    d = mean - centre
    spread = np.sum(w[..., None, None] * (cov + d[..., :, None] * d[..., None, :]), axis)
    return np.squeeze(centre, axis), spread


def begin(points, models, noise, speed=12.0):
    """New tracks at these detections, with no idea of the velocity except its usual size."""
    n, m = len(points), len(models.F)
    mean = np.zeros((n, m, 4))
    mean[..., :2] = np.asarray(points).reshape(n, 1, 2)
    cov = np.broadcast_to(np.diag([noise ** 2, noise ** 2, speed ** 2, speed ** 2]), (n, m, 4, 4)).copy()
    return Bank(mean, cov, np.broadcast_to(models.start, (n, m)).copy())


def predict(bank, models):
    """IMM mixing, then every model's own prediction."""
    if len(bank) == 0:
        return bank
    if len(models.F) > 1:
        joint = bank.weight[:, :, None] * models.switch                          # (n, from, to)
        weight = joint.sum(1)
        mean, cov = collapse(bank.mean[:, :, None], bank.cov[:, :, None], joint, 1)
    else:
        mean, cov, weight = bank.mean, bank.cov, bank.weight
    F = models.F
    return Bank((F @ mean[..., None])[..., 0], F @ cov @ np.swapaxes(F, -1, -2) + models.Q, weight)


@dataclass
class Match:
    """Everything about pairing each track with each detection."""
    likelihood: np.ndarray             # (n, z): density of the detection given the track, over its models; 0 outside the gate
    by_model: np.ndarray               # (n, m, z)
    gain: np.ndarray                   # (n, m, 4, 2)
    innovation: np.ndarray             # (n, m, z, 2)
    cov: np.ndarray                    # (n, m, 4, 4) after an update


def match(bank, points, noise, gate=16.0):
    """gate: largest squared Mahalanobis distance (2 numbers; 16 keeps 99.97% of true detections) under any model."""
    points = np.asarray(points, float).reshape(-1, 2)
    S = bank.cov[..., :2, :2] + noise ** 2 * np.eye(2)
    Si = np.linalg.inv(S)
    gain = bank.cov[..., :, :2] @ Si
    innovation = points[None, None] - bank.mean[:, :, None, :2]
    distance = np.einsum("nmzi,nmij,nmzj->nmz", innovation, Si, innovation)
    by_model = np.exp(-0.5 * distance) / (2 * np.pi * np.sqrt(np.linalg.det(S)))[..., None]
    by_model = by_model * (distance.min(1, keepdims=True, initial=np.inf) < gate)
    A = np.eye(4) - gain @ H
    cov = A @ bank.cov @ np.swapaxes(A, -1, -2) + noise ** 2 * gain @ np.swapaxes(gain, -1, -2)
    return Match(np.einsum("nm,nmz->nz", bank.weight, by_model), by_model, gain, innovation, cov)


def update(bank, found, probability, missed):
    """Update every track with every detection, weighted. probability (n, z) and missed (n,) are the chances that each
    detection, or none, came from the track; they need not add up to one."""
    if len(bank) == 0:
        return bank
    n, m, z = found.by_model.shape
    # Weight of (model, detection) given the association: how well each model explained the detection.
    share = np.divide(probability[:, None, :] * bank.weight[..., None] * found.by_model, found.likelihood[:, None, :],
                      out=np.zeros((n, m, z)), where=found.likelihood[:, None, :] > 0)
    weight = np.concatenate([share, (missed[:, None] * bank.weight)[..., None]], -1)                        # (n, m, z + 1)
    moved = bank.mean[:, :, None] + np.einsum("nmij,nmzj->nmzi", found.gain, found.innovation)
    mean = np.concatenate([moved, bank.mean[:, :, None]], 2)
    # The covariance is the same for every detection, so the mixture's spread is done without a big (n, m, z, 4, 4) array.
    total = weight.sum(-1)
    w = weight / np.maximum(total, 1e-300)[..., None]
    centre = np.einsum("nmz,nmzi->nmi", w, mean)
    d = mean - centre[:, :, None]
    hit = w[..., :-1].sum(-1)[..., None, None]
    cov = hit * found.cov + (1 - hit) * bank.cov + np.einsum("nmz,nmzi,nmzj->nmij", w, d, d)
    dead = total <= 1e-300                                                     # a model ruled out completely keeps its prediction
    centre[dead], cov[dead] = bank.mean[dead], bank.cov[dead]
    return Bank(centre, cov, total / np.maximum(total.sum(1, keepdims=True), 1e-300))
