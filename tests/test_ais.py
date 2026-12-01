"""
Тесты Python-реализации. Запуск из корня проекта:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import FUNCTION_REGISTRY, get_function
from ais import AISConfig, ImmuneNetworkOptimizer
from experiment import run_multistart, aggregate

GOLDEN = PROJECT_ROOT / "tests" / "golden" / "golden.csv"


class TestFunctionsGolden(unittest.TestCase):
    def test_golden_values(self):
        self.assertTrue(GOLDEN.exists(), "Сначала запустите scripts/make_golden.py")
        with open(GOLDEN, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 100)
        for r in rows:
            tf = get_function(r["func"], int(r["dim"]), shifted=bool(int(r["shifted"])))
            x = np.array([float(v) for v in r["x"].split(";")])
            expected = float(r["f"])
            self.assertAlmostEqual(tf(x), expected,
                                   delta=1e-9 * max(1.0, abs(expected)), msg=str(r))


class TestFunctionsProperties(unittest.TestCase):
    def test_value_at_optimum_is_zero(self):
        for name, cls in FUNCTION_REGISTRY.items():
            for dim in (2, 5):
                for shifted in (False, True):
                    if shifted and not cls.SUPPORTS_SHIFT:
                        continue
                    try:
                        tf = get_function(name, dim, shifted=shifted)
                    except ValueError:
                        continue
                    for x_opt in tf.info.x_star:
                        self.assertTrue(tf.is_feasible(x_opt), f"{name} {dim} {shifted}")
                        self.assertAlmostEqual(tf(x_opt), 0.0, delta=1e-4,
                                               msg=f"{name} dim={dim} shifted={shifted}")

    def test_nonnegative_on_random_points(self):
        rng = np.random.default_rng(0)
        for name in FUNCTION_REGISTRY:
            tf = get_function(name, 2)
            self.assertTrue(np.all(tf.evaluate_batch(tf.random_population(500, rng)) >= -1e-9), name)

    def test_batch_matches_single(self):
        rng = np.random.default_rng(1)
        for name in FUNCTION_REGISTRY:
            tf = get_function(name, 4 if name != "himmelblau" else 2)
            X = tf.random_population(20, rng)
            np.testing.assert_allclose(tf.evaluate_batch(X), [tf(x) for x in X], rtol=1e-12)

    def test_invalid_dim(self):
        with self.assertRaises(ValueError):
            get_function("himmelblau", 3)
        with self.assertRaises(ValueError):
            get_function("rosenbrock", 1)
        with self.assertRaises(ValueError):
            get_function("step", 2, shifted=True)


class TestAIS(unittest.TestCase):
    # Эталон: результаты версии до рефакторинга (поэлементные вычисления, br отсутствовал).
    REFERENCE = [
        ("rosenbrock", 2, 42, 4.339516668559641e-08, 45, 45050),
        ("rastrigin", 2, 1, 4.974793882569665, 48, 48050),
        ("rosenbrock", 4, 3, 0.0006328605135864631, 172, 172050),
        ("himmelblau", 2, 7, 3.639794356516028e-07, 60, 60050),
    ]

    def test_regression_vs_v1(self):
        for name, dim, seed, f, iters, evals in self.REFERENCE:
            res = ImmuneNetworkOptimizer(get_function(name, dim), AISConfig(seed=seed)).optimize()
            self.assertAlmostEqual(res.f_best, f, delta=1e-12 + 1e-9 * abs(f), msg=name)
            self.assertEqual(res.n_iterations, iters, name)
            self.assertEqual(res.n_evaluations, evals, name)

    def test_reproducible(self):
        tf = get_function("rastrigin", 4)
        a = ImmuneNetworkOptimizer(tf, AISConfig(seed=5, br=0.1)).optimize()
        b = ImmuneNetworkOptimizer(tf, AISConfig(seed=5, br=0.1)).optimize()
        self.assertEqual(a.f_best, b.f_best)
        np.testing.assert_array_equal(a.x_best, b.x_best)

    def test_t_end_and_stagnation(self):
        res = ImmuneNetworkOptimizer(get_function("sphere", 3), AISConfig(seed=0)).optimize()
        self.assertEqual(res.n_iterations - res.t_end, 20)  # delta_t = 20

    def test_br_keeps_population_size_and_best(self):
        tf = get_function("himmelblau", 2)
        res = ImmuneNetworkOptimizer(tf, AISConfig(seed=3, br=0.2)).optimize()
        self.assertEqual(len(res.final_population), 50)
        self.assertEqual(res.f_best, float(res.final_fitness.min()))
        self.assertTrue(np.all(np.diff(res.final_fitness) >= 0))

    def test_br_suppresses_close_antibodies(self):
        tf = get_function("rastrigin", 2)
        opt = ImmuneNetworkOptimizer(tf, AISConfig(seed=0, br=0.5))
        S = np.array([[0.0, 0.0], [0.1, 0.0], [2.0, 2.0], [2.1, 2.0], [-3.0, 1.0]])
        keep = opt._suppression_mask(S)
        self.assertEqual(keep.tolist(), [True, False, True, False, True])

    def test_br_zero_does_not_change_result(self):
        tf = get_function("rosenbrock", 2)
        a = ImmuneNetworkOptimizer(tf, AISConfig(seed=9, br=0.0)).optimize()
        b = ImmuneNetworkOptimizer(tf, AISConfig(seed=9)).optimize()
        self.assertEqual(a.f_best, b.f_best)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            AISConfig(br=-0.1)
        with self.assertRaises(ValueError):
            AISConfig(n_best=100)


class TestExperiment(unittest.TestCase):
    def test_multistart_and_aggregate(self):
        tf = get_function("himmelblau", 2)
        cfg = AISConfig(n_clones=30)
        res = run_multistart(tf, cfg, n_runs=3)
        agg = aggregate(res, tf.info.f_star)
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0].opt_dists.shape, (4,))
        for k in ("reliability", "reliability_x", "optima_found_mean", "t_end_mean"):
            self.assertIn(k, agg)
        self.assertTrue(0.0 <= agg["reliability"] <= 1.0)

    def test_step_has_no_x_metric(self):
        tf = get_function("step", 2)
        res = run_multistart(tf, AISConfig(n_clones=20), n_runs=2)
        agg = aggregate(res, tf.info.f_star, x_metric_valid=tf.info.x_metric_valid)
        self.assertTrue(np.isnan(agg["reliability_x"]))


if __name__ == "__main__":
    unittest.main()
