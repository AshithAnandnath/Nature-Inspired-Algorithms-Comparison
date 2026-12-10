"""Independent one-generation reference calculations for the vectorized updates."""
import unittest

import numpy as np

from core import BOUNDS, Optimizer, fitness, initial


class Updates(unittest.TestCase):
    def test_known_benchmark_values(self):
        point = [1, 2]
        expected = {"Sphere": 5, "Rastrigin": 5, "Rosenbrock": 100,
                    "Ackley": 20 * (1 - np.exp(-.2 * np.sqrt(2.5)))}
        for name, value in expected.items():
            self.assertAlmostEqual(fitness(point, name), value)

    def test_one_generation(self):
        n, d, seed = 20, 5, 42
        for name in BOUNDS:
            x = initial(name, n, d, seed)
            best = x[fitness(x, name).argmin()]
            for alg in ("WOA", "DE"):
                rng = np.random.default_rng(seed)
                expected = x.copy()
                if alg == "WOA":
                    a = 4 * rng.random(n) - 2
                    c = 2 * rng.random(n)
                    p = rng.random(n)
                    spiral = rng.uniform(-1, 1, n)
                    peers = rng.integers(n, size=n)
                    for i in range(n):
                        ref = best if abs(a[i]) < 1 else x[peers[i]]
                        if p[i] < .5:
                            expected[i] = ref - a[i] * abs(c[i] * ref - x[i])
                        else:
                            l = spiral[i]
                            expected[i] = best + abs(best - x[i]) * np.exp(l) * np.cos(2 * np.pi * l)
                    expected = np.clip(expected, *BOUNDS[name])
                else:
                    ranks = rng.random((n, n))
                    cross = rng.random((n, d)) < .9
                    forced = rng.integers(d, size=n)
                    for i in range(n):
                        donors = sorted((j for j in range(n) if j != i), key=lambda j: ranks[i, j])[:3]
                        u, v, w = x[donors]
                        mutant = np.clip(u + .8 * (v - w), *BOUNDS[name])
                        trial = [mutant[k] if cross[i, k] or k == forced[i] else x[i, k] for k in range(d)]
                        if fitness(trial, name) <= fitness(x[i], name):
                            expected[i] = trial
                opt = Optimizer(alg, name, x, 200, seed)
                opt.step()
                np.testing.assert_allclose(opt.x, expected, atol=1e-14)
                np.testing.assert_allclose(opt.y, fitness(expected, name))
                self.assertEqual(opt.score, min(fitness(best, name), opt.y.min()))

    def test_iteration_limits(self):
        for name in BOUNDS:
            for steps in (50, 100, 200):
                for alg in ("WOA", "DE"):
                    opt = Optimizer(alg, name, initial(name, 20, 2, 42), steps, 10042)
                    for _ in range(steps + 1):
                        opt.step()
                        self.assertTrue(((opt.x >= BOUNDS[name][0]) & (opt.x <= BOUNDS[name][1])).all())
                    self.assertEqual(opt.evals, 20 * (steps + 1))
                    self.assertEqual(len(opt.history), steps + 1)
                    self.assertTrue((np.diff(opt.history) <= 0).all())
