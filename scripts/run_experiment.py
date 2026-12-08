"""
Эксперимент по методике книги (мультистарт) + сравнение со случайным поиском.

Для каждой (функция, размерность) варьируется по одному параметру при остальных по умолчанию
(n_c, alpha, br), затем та же серия стартов прогоняется для случайного поиска с тем же бюджетом
испытаний (строка param = random_search).

Примеры:
    python scripts/run_experiment.py --quick
    python scripts/run_experiment.py --functions all --runs 30 --jobs 8
    python scripts/run_experiment.py --functions all --runs 30 --jobs 8 --shifted --out experiment_shifted.csv

С --jobs > 1 задачи (функция, размерность) считаются параллельно. Результаты качества от этого не
меняются (seed фиксированы), но столбец time_mean при параллельном запуске недостоверен.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import get_function, list_functions, TestFunction
from ais import AISConfig
from experiment import run_multistart, aggregate, RunMetrics

N_C_VALUES = [50, 100, 150, 200]
ALPHA_VALUES = [0.02, 0.04, 0.06, 0.08]
BR_VALUES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.5, 1.0, 2.0]
ALL_PARAMS = ["n_c", "alpha", "br", "rs"]

SWEEPS = {
    "n_c": ("n_clones", N_C_VALUES),
    "alpha": ("alpha", ALPHA_VALUES),
    "br": ("br", BR_VALUES),
}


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


def run_task(task: tuple) -> tuple[list[dict], list[str]]:
    """Одна пара (функция, размерность): все развёртки + RS. Возвращает строки CSV и строки лога."""
    fname, dim, params, n_runs, shifted, br_values = task
    sweeps = dict(SWEEPS)
    if br_values:
        sweeps["br"] = ("br", br_values)
    base = AISConfig(population_size=50, n_best=10, n_clones=100,
                     n_keep_after_mutation=5, alpha=0.04, stagnation_limit=20)
    rows: list[dict] = []
    log: list[str] = []

    try:
        tf = get_function(fname, dim, shifted=shifted and fname not in ("himmelblau", "step"))
    except ValueError:
        return rows, log  # размерность не поддерживается этой функцией
    f_star = tf.info.f_star
    x_valid = tf.info.x_metric_valid
    effective_shift = int(shifted and fname not in ("himmelblau", "step"))

    def add(param: str, value: float, res: list[RunMetrics]) -> dict:
        agg = aggregate(res, f_star, x_metric_valid=x_valid)
        rows.append({"func": fname, "dim": dim, "shifted": effective_shift, "n_runs": n_runs,
                     "param": param, "value": value, **agg})
        return agg

    base_res = None  # результат при параметрах по умолчанию - переиспользуем для RS
    for param in [p for p in params if p in sweeps]:
        field, values = sweeps[param]
        for v in values:
            cfg = AISConfig(**{**vars(base), field: v})
            res = run_multistart(tf, cfg, n_runs=n_runs)
            if param == "n_c" and v == base.n_clones:
                base_res = res
            agg = add(param, v, res)
            log.append(f"{fname:10s} dim={dim:2d} {param}={v:<5} "
                       f"f*min={agg['f_best_min']:.2e} rel={agg['reliability']:.2f} "
                       f"relx={agg['reliability_x']:.2f} n_f={agg['n_eval_mean']:.0f}")

    if "rs" in params:
        if base_res is None:
            base_res = run_multistart(tf, base, n_runs=n_runs)
        budget = int(np.mean([r.n_evaluations for r in base_res]))
        res_rs = [random_search(tf, budget, seed=s) for s in range(n_runs)]
        a = add("random_search", budget, res_rs)
        log.append(f"{fname:10s} dim={dim:2d} RS(n_f={budget}) "
                   f"f median={a['f_best_median']:.2e} min={a['f_best_min']:.2e} | "
                   f"AIS f median={np.median([r.f_best for r in base_res]):.2e}")
    return rows, log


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
    p.add_argument("--br-values", nargs="+", type=float, default=None,
                   help="своя сетка br вместо стандартной (например: 0 2 4 8)")
    p.add_argument("--jobs", type=int, default=1, help="число параллельных процессов")
    p.add_argument("--out", default="experiment.csv", help="имя CSV в results/")
    p.add_argument("--quick", action="store_true", help="быстрая проверка: 3 старта, dim = 2, 4")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    funcs = list_functions() if args.functions == ["all"] else args.functions
    dims, n_runs = args.dims, args.runs
    if args.quick:
        dims, n_runs = [2, 4], 3

    tasks = [(f, d, args.params, n_runs, args.shifted, args.br_values) for f in funcs for d in dims]
    t_start = time.perf_counter()
    rows: list[dict] = []

    def consume(result: tuple[list[dict], list[str]]) -> None:
        task_rows, log = result
        rows.extend(task_rows)
        for line in log:
            print(line, flush=True)

    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for result in pool.map(run_task, tasks):
                consume(result)
    else:
        for task in tasks:
            consume(run_task(task))

    if not rows:
        sys.exit("Нет данных: проверьте --functions и --dims")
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
