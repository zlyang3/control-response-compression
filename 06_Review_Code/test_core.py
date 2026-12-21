"""Offline tests for the synthetic examples and GaussianAvatars replay."""
import io
import json
from pathlib import Path
import unittest
import numpy as np

from encore import allocation, delivery, metrics, sensitivity
from encore.domains import DOMAINS
from review import allocate, replay, score
import reproduce_ga as ga


def example(name):
    return json.loads((Path(__file__).parent / "examples" / "synthetic" / name).read_text())


class TestCore(unittest.TestCase):
    def test_response_and_weights(self):
        ref = np.zeros((4, 1))
        pred = np.array([[3.], [-1.], [1.], [1.]])
        scores = metrics.paired_scores(pred, ref, [(0, 1), (0, 2), (0, 3)])
        self.assertAlmostEqual(scores["S"], 1.5)
        self.assertAlmostEqual(scores["Sw"], 2)
        self.assertAlmostEqual(scores["R"], 8/3)
        self.assertAlmostEqual(metrics.expression_score({0: pred}, {0: ref})["mv_expression_delta"], 8/3)
        # Common signed error cancels even when it is not small.
        first, second = io.BytesIO(), io.BytesIO()
        for buf, data in ((first, ref), (second, ref+3)):
            np.save(buf, data)
            buf.seek(0)
        self.assertEqual(score(second, first, ["0:1", "0:2"])["response_mae"], 0)

    def test_perturbation_and_pooling(self):
        x = np.array([[0.1], [-0.2]], dtype=np.float32)
        p = list(sensitivity.perturbations(DOMAINS["gaussianavatars"], "opacity", 0, x, .01, [1,2,3]))
        self.assertEqual(len(p), 6)
        for _, _, _, n in p:
            self.assertAlmostEqual(n, .01, places=6)
        self.assertAlmostEqual(replay(example("runs.json"))["R"]["base"], .1)
        q = np.array([[1., 0., 0., 0.]])
        self.assertEqual(DOMAINS["r3dg"].err("rotation", q, -q), 0.)

    def test_deformation(self):
        d = sensitivity.deformation_sensitivity({"jaw": np.zeros(2)}, {"jaw": np.array([3.,4.])},
                                              lambda g, v: 10.)
        self.assertEqual(d["jaw"], 2.)
        pooled = sensitivity.joint_shared({"a": {"s": 1, "d": 2}, "b": {"s": 2, "d": 1}},
                                           {"a": {"s": 2, "d": 1}, "b": {"s": 1, "d": 1}})
        self.assertAlmostEqual(pooled["s"], (1/4 + 2/3)/2)

    def test_budgets(self):
        self.assertEqual(allocate(example("nominal.json"))["depths"], {"base": 6, "change": 8})
        self.assertEqual(allocate(example("bytes.json")),
                         {"depths": {"position": 16, "base": 6, "change": 8}, "bytes": 93})
        with self.assertRaises(ValueError):
            allocation.allocate({"a": {6: 1}}, {"a": 2}, 13, bits=[6])
        candidates = [(80, .2, {"g": 6}), (90, .1, {"g": 7})]
        self.assertEqual(delivery.select(candidates, 90, lambda p: {6:82, 7:92}[p["g"]])[0], 82)


class TestGaussianAvatars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights, cls.decisions = ga.solve()
        cls.reference = ga.compare(cls.decisions)

    def test_reassignment(self):
        self.assertAlmostEqual(self.weights["R"]["xyz"] / self.weights["S"]["xyz"], 1.3269042)
        medians = [round(ga.reassignment(self.decisions, d), 1) for d in ga.RATES]
        self.assertEqual(medians, [9.5, 7.6, 6.4])

    def test_table_s2(self):
        # Published response MAE reductions and identity bootstrap limits, in percent.
        expected = {
            ("GSCodec", "S"): [60.19, 41.40, 71.24],
            ("Draco", "S"): [33.85, 14.57, 52.95],
            ("GSCodec", "Sw"): [60.27, 41.44, 71.31],
            ("Draco", "Sw"): [33.85, 14.57, 52.95],
        }
        for key, values in expected.items():
            with self.subTest(comparison=key):
                response = ga.gains(self.reference, *key)[1]
                np.testing.assert_array_equal(np.round(response, 2), values)


if __name__ == "__main__":
    unittest.main()
