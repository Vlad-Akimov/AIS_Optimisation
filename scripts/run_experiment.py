"""
Эксперимент по методике книги (мультистарт) + сравнение со случайным поиском.

Примеры:
    python scripts/run_experiment.py --quick
    python scripts/run_experiment.py --functions rosenbrock rastrigin himmelblau --runs 30
    python scripts/run_experiment.py --functions all --shifted --out experiment_shifted.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import get_function, list_functions, TestFunction
from ais import AISConfig
from experiment import run_multistart, aggregate, RunMetrics

N_C_VALUES = [50, 100, 150, 200]
ALPHA_VALUES = [0.02, 0.04, 0.06, 0.08]
BR_VALUES = [0.0, 0.05, 0.10, 0.15, 0.20]
ALL_PARAMS = ["n_c", "alpha", "br", "rs"]


def random_search(test_func: TestFunction, n_evals: int, seed: int,
                  batch: int = 10_000) -> RunMetrics:
    """Простейший случайный поиск (baseline) с тем же бюджетом испытаний."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_f, best_x, left = np.inf, None, n_evals
    while left > 0:
        m = min(batch, left)
        X = test_func.random_population(m, rng)
        f = test_func.evaluate_batch(X)
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = float(f[i]), X[i].copy()
        left -= m
    wall = time.perf_counter() - t0
    return RunMetrics(
        f_best=best_f, n_iterations=0, t_end=0, n_evaluations=n_evals,
        wall_time=wall,
        dist_opt=test_func.distance_to_nearest_optimum(best_x),
        opt_dists=test_func.distances_to_optima(best_x),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--functions", nargs="+", default=["rosenbrock", "rastrigin", "himmelblau"],
                   help=f"имена функций или 'all'. Доступны: {', '.join(list_functions())}")
    p.add_argument("--dims", nargs="+", type=int, default=[2, 4, 6, 8, 10])
    p.add_argument("--runs", type=int, default=30, help="число стартов (в книге 30)")
    p.add_argument("--params", nargs="+", choices=ALL_PARAMS, default=ALL_PARAMS,
                   help="что исследовать: n_c, alpha, br, rs (сравнение с RS)")
    p.add_argument("--shifted", action="store_true", help="сдвинуть оптимумы (где поддерживается)")
    p.add_argument("--out", default="experiment.csv", help="имя CSV в results/")
    p.add_argument("--quick", action="store_true", help="быстрая проверка: 3 старта, dim = 2, 4")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    funcs = list_functions() if args.functions == ["all"] else args.functions
    dims, n_runs = args.dims, args.runs
    if args.quick:
        dims, n_runs = [2, 4], 3

    base = AISConfig(population_size=50, n_best=10, n_clones=100,
                     n_keep_after_mutation=5, alpha=0.04, stagnation_limit=20)
    sweeps = {
        "n_c": ("n_clones", N_C_VALUES),
        "alpha": ("alpha", ALPHA_VALUES),
        "br": ("br", BR_VALUES),
    }

    rows: list[dict] = []
    t_start = time.perf_counter()

    for fname in funcs:
        for dim in dims:
            try:
                tf = get_function(fname, dim, shifted=args.shifted and fname != "himmelblau"
                                  and fname != "step")
            except ValueError:
                continue  # размерность не поддерживается этой функцией
            fv = tf.info.f_star
            xv = tf.info.x_metric_valid

            def add(param: str, value: float, res: list[RunMetrics]) -> dict:
                agg = aggregate(res, fv, x_metric_valid=xv)
                rows.append({"func": fname, "dim": dim, "shifted": int(args.shifted),
                             "param": param, "value": value, **agg})
                return agg

            for param in [p for p in args.params if p in sweeps]:
                field, values = sweeps[param]
                for v in values:
                    cfg = AISConfig(**{**vars(base), field: v})
                    agg = add(param, v, run_multistart(tf, cfg, n_runs=n_runs))
                    print(f"{fname:10s} dim={dim:2d} {param}={v:<5} "
                          f"f*min={agg['f_best_min']:.2e} rel={agg['reliability']:.2f} "
                          f"relx={agg['reliability_x']:.2f} n_f={agg['n_eval_mean']:.0f}",
                          flush=True)

            if "rs" in args.params:
                res_ais = run_multistart(tf, base, n_runs=n_runs)
                budget = int(np.mean([r.n_evaluations for r in res_ais]))
                res_rs = [random_search(tf, budget, seed=s) for s in range(n_runs)]
                a = add("random_search", budget, res_rs)
                print(f"{fname:10s} dim={dim:2d} RS(n_f={budget}) "
                      f"f mean={a['f_best_mean']:.2e} min={a['f_best_min']:.2e} | "
                      f"AIS f mean={np.mean([r.f_best for r in res_ais]):.2e}", flush=True)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / args.out
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {csv_path} ({len(rows)} rows, {time.perf_counter() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
