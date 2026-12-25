import itertools
import unittest

import numpy as np

from mtt import filters, scenario, scores, trackers

SENSOR = scenario.Sensor()


def exact_pairings(ratio):
    """Every one-to-one pairing, weighed and added up: what belief propagation approximates."""
    n, z = ratio.shape
    probability, missed, total = np.zeros((n, z)), np.zeros(n), 0.0
    for choice in itertools.product(range(-1, z), repeat=n):
        used = [c for c in choice if c >= 0]
        if len(set(used)) < len(used):
            continue
        weight = np.prod([ratio[i, c] for i, c in enumerate(choice) if c >= 0])
        total += weight
        for i, c in enumerate(choice):
            if c >= 0:
                probability[i, c] += weight
            else:
                missed[i] += weight
    return probability / total, missed / total


class Scenes(unittest.TestCase):
    def test_motion(self):
        """A quarter turn at 0.1 rad/s and 10 m/s: a circle of radius 100 m."""
        states = np.array([[0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 3.0, 4.0]])
        after = scenario.step(states, np.array([0.1, 0.0]), np.pi / 2 / 0.1)
        np.testing.assert_allclose(after[0], [100, 100, 0, 10], atol=1e-9)
        np.testing.assert_allclose(after[1, :2], np.array([3, 4]) * np.pi / 2 / 0.1, atol=1e-4)

    def test_sensor(self):
        rng, places = np.random.default_rng(0), np.full((10, 2), 500.0)
        scans = [SENSOR.scan(places, rng) for _ in range(2000)]
        real = np.concatenate([p[s >= 0] for p, s in scans])
        self.assertAlmostEqual(len(real) / 20000, 0.9, delta=0.01)
        self.assertAlmostEqual(np.mean([np.sum(s < 0) for _, s in scans]), 20, delta=0.4)
        np.testing.assert_allclose(real.std(0), 5, atol=0.1)

    def test_targets_come_and_go(self):
        scene = scenario.busy_scene(SENSOR, np.random.default_rng(1))
        counts = [len(scene.alive(k)) for k in range(len(scene.scans))]
        self.assertGreater(len(set(counts)), 2)
        for k, (points, source) in enumerate(scene.scans):                        # each detection is near the target it names
            real = source >= 0
            self.assertTrue(np.all(np.linalg.norm(points[real] - scene.states[k, source[real], :2], axis=1) < 30))
        inside = scene.states[..., :2][~np.isnan(scene.states[..., 0])]
        self.assertTrue(np.all((inside >= 0) & (inside <= SENSOR.size)))


class Filters(unittest.TestCase):
    def test_turning_model_follows_a_turn(self):
        x = np.array([10.0, 20.0, 5.0, -3.0])
        F, _ = filters.motion(0.15, 1.0, 1.0)
        np.testing.assert_allclose(F @ x, scenario.step(x[None], np.array([0.15]), 1.0)[0], atol=1e-12)

    def test_one_track_is_a_kalman_filter(self):
        models, z = filters.straight(), np.array([[12.0, -7.0]])
        bank = filters.predict(filters.begin(np.zeros((1, 2)), models, 5.0), models)
        found = filters.match(bank, z, 5.0, gate=np.inf)
        after = filters.update(bank, found, np.ones((1, 1)), np.zeros(1))
        P, H = bank.cov[0, 0], filters.H
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + 25 * np.eye(2))
        np.testing.assert_allclose(after.mean[0, 0], bank.mean[0, 0] + K @ (z[0] - H @ bank.mean[0, 0]))
        np.testing.assert_allclose(after.cov[0, 0], (np.eye(4) - K @ H) @ P, atol=1e-9)

    def test_mixture_update_matches_the_long_way(self):
        """Two detections and a possible miss: the collapsed mean and covariance, worked out one case at a time."""
        models = filters.turning()
        bank = filters.predict(filters.begin(np.array([[0.0, 0.0]]), models, 5.0), models)
        points, p, missed = np.array([[8.0, 1.0], [-3.0, 6.0]]), np.array([[0.5, 0.3]]), np.array([0.2])
        found = filters.match(bank, points, 5.0, gate=np.inf)
        after = filters.update(bank, found, p, missed)
        for m in range(3):
            w = np.array([p[0, j] * bank.weight[0, m] * found.by_model[0, m, j] / found.likelihood[0, j] for j in range(2)] + [missed[0] * bank.weight[0, m]])
            means = np.array([bank.mean[0, m] + found.gain[0, m] @ found.innovation[0, m, j] for j in range(2)] + [bank.mean[0, m]])
            covs = np.array([found.cov[0, m], found.cov[0, m], bank.cov[0, m]])
            mean = w @ means / w.sum()
            cov = sum(wi * (c + np.outer(x - mean, x - mean)) for wi, c, x in zip(w, covs, means)) / w.sum()
            np.testing.assert_allclose(after.mean[0, m], mean, atol=1e-10)
            np.testing.assert_allclose(after.cov[0, m], cov, atol=1e-9)
            self.assertAlmostEqual(after.weight[0, m], w.sum())

    def test_models_mix_before_they_predict(self):
        """Each model starts from a blend of all of them, weighted by how likely a switch into it is."""
        rng, models = np.random.default_rng(6), filters.turning()
        A = rng.normal(size=(1, 3, 4, 4))
        bank = filters.Bank(rng.normal(0, 10, (1, 3, 4)), A @ np.swapaxes(A, -1, -2), np.array([[0.5, 0.3, 0.2]]))
        after = filters.predict(bank, models)
        for b in range(3):
            w = bank.weight[0] * models.switch[:, b]
            self.assertAlmostEqual(after.weight[0, b], w.sum())
            w = w / w.sum()
            x = w @ bank.mean[0]
            P = sum(wi * (Pi + np.outer(xi - x, xi - x)) for wi, xi, Pi in zip(w, bank.mean[0], bank.cov[0]))
            np.testing.assert_allclose(after.mean[0, b], models.F[b] @ x)
            np.testing.assert_allclose(after.cov[0, b], models.F[b] @ P @ models.F[b].T + models.Q[b], atol=1e-9)

    def test_honest_about_its_errors(self):
        """Targets that move exactly as the model says: the squared error, weighed by the covariance, averages 4."""
        rng, models, n = np.random.default_rng(3), filters.straight(1.0), 400
        noise = np.linalg.cholesky(models.Q[0] + 1e-9 * np.eye(4))
        x = np.column_stack([rng.uniform(0, 1000, (n, 2)), rng.normal(0, 12, (n, 2))])
        bank = filters.begin(x[:, :2] + rng.normal(0, 5, (n, 2)), models, 5.0)
        for _ in range(20):
            x = x @ models.F[0].T + rng.normal(size=(n, 4)) @ noise.T
            bank = filters.predict(bank, models)
            found = filters.match(bank, x[:, :2] + rng.normal(0, 5, (n, 2)), 5.0, gate=np.inf)
            bank = filters.update(bank, found, np.eye(n), np.zeros(n))
        mean, cov = bank.summary()
        self.assertAlmostEqual(np.mean(np.einsum("ni,nij,nj->n", x - mean, np.linalg.inv(cov), x - mean)), 4.0, delta=0.4)

    def test_imm_notices_a_turn(self):
        models = filters.turning()
        x = np.array([[500.0, 500.0, 15.0, 0.0]])
        bank, weights = filters.begin(x[:, :2], models, 5.0), []
        for k in range(40):
            x = scenario.step(x, np.array([0.15 if k >= 20 else 0.0]), 1.0)
            bank = filters.predict(bank, models)
            bank = filters.update(bank, filters.match(bank, x[:, :2], 5.0), np.ones((1, 1)), np.zeros(1))
            weights.append(bank.weight[0])
        self.assertEqual(np.argmax(weights[19]), 0)
        self.assertGreater(weights[34][1], 0.7)                                  # the left-turn model
        np.testing.assert_allclose(np.sum(weights, 1), 1)


class Pairing(unittest.TestCase):
    def test_one_track_is_exact(self):
        ratio = np.array([[2.0, 0.5, 3.0]])
        p, missed, fresh = trackers.pairing_probabilities(ratio)
        np.testing.assert_allclose(p[0], ratio[0] / 6.5)
        self.assertAlmostEqual(missed[0], 1 / 6.5)
        np.testing.assert_allclose(fresh, 1 - p[0])

    def test_against_adding_up_every_pairing(self):
        rng = np.random.default_rng(4)
        for _ in range(20):
            ratio = np.exp(rng.normal(0, 1.5, (3, 4))) * (rng.random((3, 4)) < 0.7)
            p, missed, fresh = trackers.pairing_probabilities(ratio)
            exact, exact_missed = exact_pairings(ratio)
            np.testing.assert_allclose(p, exact, atol=0.08)
            np.testing.assert_allclose(missed, exact_missed, atol=0.08)
            np.testing.assert_allclose(p.sum(1) + missed, 1, atol=1e-6)
            np.testing.assert_allclose(p.sum(0) + fresh, 1, atol=1e-4)

    def test_nothing_to_pair(self):
        for shape in ((0, 3), (2, 0), (0, 0)):
            p, missed, fresh = trackers.pairing_probabilities(np.zeros(shape))
            self.assertEqual(p.shape, shape)
            np.testing.assert_allclose(missed, 1)
            np.testing.assert_allclose(fresh, 1)


class Tracking(unittest.TestCase):
    def follow(self, tracker, detections):
        return [tracker.scan(points) for points in detections]

    def test_one_clean_target(self):
        clean = scenario.Sensor(clutter=0.5)
        path = np.column_stack([100 + 10 * np.arange(20), 200 + 5 * np.arange(20)])
        for tracker in (trackers.Nearest(clean, filters.straight()), trackers.Probabilistic(clean, filters.turning())):
            labels, mean, _ = self.follow(tracker, [p[None] for p in path])[-1]
            self.assertEqual(len(labels), 1)
            np.testing.assert_allclose(mean[0], [*path[-1], 10, 5], atol=1.0)

    def test_starting_and_ending_rules(self):
        tracker, here = trackers.Nearest(SENSOR, filters.straight(), confirm=3, window=4, drop=2), np.array([[500.0, 500.0]])
        nothing = np.zeros((0, 2))
        counts = [len(labels) for labels, _, _ in self.follow(tracker, [here, here, nothing, here, nothing, nothing])]
        self.assertEqual(counts, [0, 0, 0, 1, 1, 0])
        self.assertEqual(len(trackers.Nearest(SENSOR, filters.straight()).scan(here)[0]), 0)

    def test_existence_rises_and_falls(self):
        tracker = trackers.Probabilistic(scenario.Sensor(detection=0.9), filters.straight())
        chance = []
        for k in range(10):
            tracker.scan(np.array([[500.0, 500.0]]) if k < 5 else np.zeros((0, 2)))
            chance.append(tracker.exists.max() if len(tracker.exists) else 0.0)
        self.assertTrue(np.all(np.diff(chance[:5]) > 0) and np.all(np.diff(chance[4:]) <= 0))
        self.assertGreater(chance[4], 0.99)
        self.assertLess(chance[-1], 0.05)

    def test_probabilistic_beats_nearest_in_clutter(self):
        thick, results = scenario.Sensor(clutter=60), {}
        for name in ("nearest", "probabilistic"):
            ospa = []
            for seed in range(3):
                scene = scenario.busy_scene(thick, np.random.default_rng(seed), scans=50)
                tracker = trackers.Nearest(thick, filters.turning(), 4, 5, 3) if name == "nearest" else trackers.Probabilistic(thick, filters.turning())
                for k, (points, _) in enumerate(scene.scans):
                    ospa.append(scores.compare(scene.states[k, scene.alive(k), :2], tracker.scan(points)[1][:, :2]).ospa)
            results[name] = np.mean(ospa)
        self.assertLess(results["probabilistic"], results["nearest"])

    def test_told_tracker_keeps_every_label(self):
        scene, tracker = scenario.busy_scene(SENSOR, np.random.default_rng(5), scans=30), trackers.Told(SENSOR, filters.turning())
        for k, (points, source) in enumerate(scene.scans):
            labels, mean, _ = tracker.scan(points, source, scene.alive(k))
            self.assertTrue(set(labels) <= set(scene.alive(k)))
        near = np.linalg.norm(mean[:, :2] - scene.states[29, labels, :2], axis=1)
        self.assertLess(np.median(near), 8)


class Scores(unittest.TestCase):
    def test_known_values(self):
        truth = np.array([[0.0, 0.0], [100.0, 0.0]])
        self.assertEqual(scores.compare(truth, truth[::-1]).ospa, 0)
        off = scores.compare(truth, truth + [3.0, 4.0])
        self.assertAlmostEqual(off.ospa, 5.0)
        self.assertAlmostEqual(off.gospa, np.sqrt(50))
        one = scores.compare(truth, truth[:1])
        self.assertEqual((one.missed, one.false), (1, 0))
        self.assertAlmostEqual(one.ospa, 30 / np.sqrt(2))
        self.assertAlmostEqual(one.gospa, 30 / np.sqrt(2))
        far = scores.compare(truth[:1], np.array([[500.0, 0.0]]))
        self.assertEqual((far.missed, far.false, len(far.pairs)), (1, 1, 0))
        self.assertAlmostEqual(far.ospa, 30)
        self.assertEqual(scores.compare(np.zeros((0, 2)), np.zeros((0, 2))).ospa, 0)
        self.assertEqual(scores.compare(np.zeros((0, 2)), truth).false, 2)

    def test_label_changes(self):
        identities = scores.Identities()
        for labels in ([7, 8], [7, 8], [8, 7], [8, 9]):
            identities.add([(0, 0), (1, 1)], [0, 1], labels)
        self.assertEqual(identities.switches, 3)


if __name__ == "__main__":
    unittest.main()
