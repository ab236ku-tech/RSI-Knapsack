"""Forward-only tests. No optimizer steps or parameter updates."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from decoder import archive_indices
from evaluate import measure, supported
from experiment import make_model, read_json, setup
from labels import HYBRID, LINEAR, RULES, TCHE, choose, run_name
from problem import objectives, rewards
from run_experiment import check_pairing
from train import BASE, generate


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup("cpu", 2)

    def test_non_supported_choice(self):
        front = np.array([[1, 11], [5, 5], [11, 1]])
        np.testing.assert_array_equal(supported(front), [True, False, True])
        p = np.array([0.5], np.float32)
        for rule, expected in zip(RULES, [0, 1, 1], strict=True):
            _, w, _, _ = choose(front[None], p, rule)
            self.assertEqual(w.item(), expected)
        np.testing.assert_array_equal(
            supported(np.array([[1, 11], [6, 6], [11, 1]])), True
        )

    def test_endpoints_ties_and_identical(self):
        values = np.array([[[7, 1], [7, 2], [6, 5], [7, 2]]] * 2)
        p = np.array([1.0, 0.0])
        for rule in (TCHE, HYBRID):
            _, w, _, _ = choose(values, p, rule)
            self.assertEqual(w.tolist(), [1, 2])
            self.assertEqual(choose(np.ones((1, 16, 2)), p[:1], rule)[1].item(), 0)
        with self.assertRaises(ValueError):
            choose(values, p, HYBRID, 1.1)

    def test_scalarization(self):
        rng = np.random.default_rng(1)
        v = rng.integers(1, 101, (300, 16, 2))
        p = rng.random(len(v), dtype=np.float32)
        np.testing.assert_array_equal(
            choose(v, p, LINEAR)[0], rewards(None, v, p, "weighted")
        )
        for rule in (TCHE, HYBRID):
            score, win, aux, _ = choose(v, p, rule)
            for i, (f, lam) in enumerate(zip(v, p, strict=True)):
                z = f.max(0)
                weights = np.array([lam, 1 - float(lam)])
                gap = (z - f) * weights
                loss = gap.max(1)
                if rule == HYBRID:
                    loss = 0.5 * (loss + gap.sum(1))
                self.assertAlmostEqual(-score[i, win[i]], loss.min(), places=4)
                self.assertTrue(aux["nondominated"][i, win[i]])

    def test_forward_and_pairing(self):
        cfg = read_json(BASE / "config.json")
        cfg.update(train_size=7, batch=4)
        torch.manual_seed(11)
        model = make_model(cfg, "cpu")
        for groups in (1, 4):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for rule in RULES:
                    dest = root / run_name(rule, 11)
                    (dest / "r01").mkdir(parents=True)
                    torch.save(model.state_dict(), dest / "M0.pt")
                    file = dest / "r01" / "samples.npz"
                    (x, c, p, y), stats = generate(
                        model, dict(cfg, groups=groups, label_rule=rule), 11, 1, file
                    )
                    self.assertEqual(stats["candidate_count"], 112)
                    self.assertEqual(stats["label_count"], 7)
                    with np.load(file) as z:
                        np.testing.assert_array_equal(
                            z["values"], objectives(x, c, z["actions"])
                        )
                        np.testing.assert_array_equal(p, z["proposal_pref"][:, 0])
                        np.testing.assert_array_equal(
                            y, z["actions"][np.arange(7), z["winner"]]
                        )
                check_pairing(root, 11, RULES)

    def test_archive_and_coverage(self):
        pf = np.array([[11, 21], [15, 15], [21, 11]])
        values = np.vstack([pf, [2, 2], [15, 15]])
        front = values[archive_indices(values, 2)]
        a = measure(front, pf, supported(pf), values)
        self.assertEqual(a["nd_count"], 2)
        self.assertEqual(a["unsupported_lost"], 1)
        self.assertEqual(a["unsupported_proposed"], 1)


if __name__ == "__main__":
    unittest.main()
