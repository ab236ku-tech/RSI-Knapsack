import unittest
from run import CORE, EXTRA, config, measure
from types import SimpleNamespace
import numpy as np


class FinalTests(unittest.TestCase):
    def test_factor_pairs(self):
        for a, b, factor in [
            ("RecursiveFixedTemp", "FrozenTeacher", "frozen"),
            ("Full", "RecursiveFixedTemp", "adaptive"),
            ("Full", "NoCapacity", "capacity"),
            ("Full", "NoRollback", "rollback"),
        ]:
            x, y = [config(name, 11, False) for name in (a, b)]
            for c in (x, y):
                c.pop("arm")
                self.assertEqual(c["model"].pop("capacity_head"), c["capacity"])
            self.assertEqual([key for key in x if x[key] != y[key]], [factor])

    def test_budget(self):
        for name in CORE | EXTRA:
            c = config(name, 22, False)
            self.assertEqual(
                (c["rounds"], c["train_size"], c["epochs"], c["batch"]),
                (10, 500, 5, 64),
            )

    def test_metrics(self):
        front = np.array([[1, 4], [2, 3], [4, 1]])
        ds = SimpleNamespace(fronts=[front], pref=np.linspace(0, 1, 21))
        r = measure(ds, [front])[0]
        self.assertEqual(r["coverage_pct"], 100)
        self.assertEqual(r["hv_ratio"], 1)
        self.assertEqual(r["igd"], 0)
        self.assertEqual(r["set_gap_pct"], 0)
