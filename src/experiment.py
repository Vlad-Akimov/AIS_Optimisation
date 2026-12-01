"""Мультистарт, метрики, прогон эксперимента (методика: spec/ALGORITHM.md)."""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import TYPE_CHECKING

import numpy as np

from ais import ImmuneNetworkOptimizer, AISConfig, AISResult

if TYPE_CHECKING:
    from functions import TestFunction


@dataclass
class RunMetrics:
    """Метрики одного запуска."""
    f_best: float
    n_iterations: int
    t_end: int
    n_evaluations: int
    wall_time: float
    dist_opt: float          # расстояние x_best до ближайшего известного оптимума
    opt_dists: np.ndarray    # расстояния от ближайшего антитела финальной популяции до каждого оптимума


def _opt_dists(test_func: "TestFunction", X: np.ndarray) -> np.ndarray:
    """Для каждого оптимума - расстояние до ближайшей точки множества X (форма (m, dim))."""
    return np.array([
        np.linalg.norm(X - x_opt, axis=1).min() for x_opt in test_func.info.x_star
    ])


def run_multistart(
    test_func: "TestFunction",
    config: AISConfig,
    n_runs: int = 30,
    seed_base: int = 0,
) -> list[RunMetrics]:
    """n_runs запусков с разными seed - методика мультистарта (стр. 12 книги)."""
    results: list[RunMetrics] = []
    for r in range(n_runs):
        cfg_dict = asdict(config)
        cfg_dict["seed"] = seed_base + r
        cfg = AISConfig(**cfg_dict)

        optimizer = ImmuneNetworkOptimizer(test_func, cfg)
        t0 = time.perf_counter()
        res: AISResult = optimizer.optimize()
        wall = time.perf_counter() - t0

        results.append(
            RunMetrics(
                f_best=res.f_best,
                n_iterations=res.n_iterations,
                t_end=res.t_end,
                n_evaluations=res.n_evaluations,
                wall_time=wall,
                dist_opt=test_func.distance_to_nearest_optimum(res.x_best),
                opt_dists=_opt_dists(test_func, res.final_population),
            )
        )
    return results


def aggregate(
    results: list[RunMetrics],
    f_star: float,
    tol: float = 1e-3,
    tol_x: float = 0.05,
    x_metric_valid: bool = True,
) -> dict:
    """
    Средние метрики и надёжность.
      reliability   - доля запусков с f_best < f_star + tol (абсолютный допуск; для f_star != 0 - относительный);
      reliability_x - доля запусков с x_best ближе tol_x к оптимуму (nan, если метрика не определена);
      optima_found_mean / optima_all_rate - по финальным популяциям (для функций с несколькими оптимумами).
    """
    f_bests = np.array([r.f_best for r in results])
    n_iters = np.array([r.n_iterations for r in results])
    t_ends = np.array([r.t_end for r in results])
    n_evals = np.array([r.n_evaluations for r in results])
    times = np.array([r.wall_time for r in results])
    dists = np.array([r.dist_opt for r in results])
    opt_d = np.array([r.opt_dists for r in results])  # (runs, n_optima)

    if f_star == 0:
        success_f = f_bests < tol
    else:
        success_f = f_bests < (f_star + tol * abs(f_star))

    if x_metric_valid:
        reliability_x = float((dists <= tol_x).mean())
        found = (opt_d <= tol_x).sum(axis=1)
        optima_found_mean = float(found.mean())
        optima_all_rate = float((found == opt_d.shape[1]).mean())
    else:
        reliability_x = optima_found_mean = optima_all_rate = float("nan")

    return {
        "f_best_mean": float(f_bests.mean()),
        "f_best_min": float(f_bests.min()),
        "f_best_max": float(f_bests.max()),
        "f_best_std": float(f_bests.std()),
        "f_best_median": float(np.median(f_bests)),
        "n_iter_mean": float(n_iters.mean()),
        "n_iter_std": float(n_iters.std()),
        "t_end_mean": float(t_ends.mean()),
        "t_end_std": float(t_ends.std()),
        "n_eval_mean": float(n_evals.mean()),
        "n_eval_std": float(n_evals.std()),
        "time_mean": float(times.mean()),
        "reliability": float(success_f.mean()),
        "reliability_x": reliability_x,
        "optima_found_mean": optima_found_mean,
        "optima_all_rate": optima_all_rate,
    }
