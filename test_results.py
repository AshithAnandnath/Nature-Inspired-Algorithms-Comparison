"""Check the committed experiment without regenerating its timing measurements."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from core import BOUNDS, fitness, initial
from experiment import summarize


class SavedExperiment(unittest.TestCase):
    def test_paired_histories_and_statistics(self):
        directory = Path(__file__).parent / "results"
        keys = ["function", "dimension", "seed", "algorithm"]
        read = lambda name: pd.read_csv(directory / name, float_precision="round_trip")
        raw = read("raw_runs.csv").set_index(keys).sort_index()
        hist = read("histories.csv").set_index(keys).sort_index()
        expected = pd.MultiIndex.from_product(
            [sorted(BOUNDS), [10, 30, 50], range(30), ["DE", "WOA"]], names=keys)
        pd.testing.assert_index_equal(raw.index, expected)
        pd.testing.assert_index_equal(hist.index, expected)
        self.assertEqual(list(hist.columns), list(map(str, range(201))))
        self.assertTrue(np.isfinite(hist).all().all())
        self.assertTrue((np.diff(hist, axis=1) <= 0).all())
        np.testing.assert_array_equal(raw.fitness, hist["200"])
        np.testing.assert_array_equal(raw.success, raw.fitness <= 1e-6)
        self.assertTrue((raw.evaluations == 6030).all())
        for (name, dim, seed, _), start in hist["0"].items():
            self.assertAlmostEqual(start, fitness(initial(name, 30, dim, seed), name).min(), places=7)
        stats = summarize(raw.reset_index()).set_index(["function", "dimension", "algorithm"]).sort_index()
        saved = read("summary.csv").set_index(stats.index.names).sort_index()
        np.testing.assert_allclose(stats, saved[stats.columns], rtol=1e-12, atol=0)
        pairs = raw.fitness.unstack()
        wins = (pairs.WOA < pairs.DE).groupby(["function", "dimension"]).sum()
        comparison = read("comparison.csv").set_index(wins.index.names).sort_index()
        np.testing.assert_array_equal(wins, comparison.woa_wins)
        self.assertEqual(int(wins.sum()), 360)


if __name__ == "__main__":
    unittest.main()
