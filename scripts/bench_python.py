"""
Python-раннер мультистарта с той же схемой вывода, что у C++ (cpp/main.cpp) и Java (java/Bench.java).

    python scripts/bench_python.py --funcs rosenbrock,rastrigin --dims 2,10 --runs 30 --out results/runs_python.csv
    python scripts/bench_python.py --impl loop ...     # вычисление функции по одному антителу (как в первой версии)

--impl numpy (по умолчанию) - векторизованное вычисление популяции, метка языка 'python';
--impl loop                 - по одному вызову функции на антитело, метка 'python_loop'.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import get_function, list_functions, FUNCTION_REGISTRY
from ais import AISConfig, ImmuneNetworkOptimizer

HEADER = ("lang,func,dim,shifted,n_c,alpha,br,run,seed,f_best,n_iterations,t_end,"
          "n_evaluations,time_s,dist_opt,optima_found,n_optima")
TOL_X = 0.05  # радиус для подсчёта найденных оптимумов


class LoopOptimizer(ImmuneNetworkOptimizer):
    """Вариант с вычислением функции по одному антителу (медленный, для сравнения)."""

    def _evaluate_population(self, S):
        self.n_evaluations += len(S)
        return np.array([self.test_func(x) for x in S])


def num(v: float) -> str:
    return "nan" if math.isnan(v) else repr(float(v))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--funcs", default="rosenbrock")
    p.add_argument("--dims", default="2")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--n_c", type=int, default=100)
    p.add_argument("--alpha", type=float, default=0.04)
    p.add_argument("--br", type=float, default=0.0)
    p.add_argument("--shifted", type=int, default=0)
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--impl", choices=["numpy", "loop"], default="numpy")
    a = p.parse_args()

    funcs = list_functions() if a.funcs == "all" else a.funcs.split(",")
    dims = [int(d) for d in a.dims.split(",")]
    lang = "python" if a.impl == "numpy" else "python_loop"
    Opt = ImmuneNetworkOptimizer if a.impl == "numpy" else LoopOptimizer

    out = open(a.out, "w", encoding="utf-8", newline="\n") if a.out else sys.stdout
    out.write(HEADER + "\n")

    for fname in funcs:
        for dim in dims:
            supports = FUNCTION_REGISTRY[fname].SUPPORTS_SHIFT
            shifted = bool(a.shifted) and supports
            try:
                tf = get_function(fname, dim, shifted=shifted)
            except ValueError:
                continue  # размерность не поддерживается

            for w in range(a.warmup):
                Opt(tf, AISConfig(n_clones=a.n_c, alpha=a.alpha, br=a.br, seed=1_000_000 + w)).optimize()

            for r in range(a.runs):
                seed = a.seed_base + r
                cfg = AISConfig(n_clones=a.n_c, alpha=a.alpha, br=a.br, seed=seed)
                opt = Opt(tf, cfg)
                t0 = time.perf_counter()
                res = opt.optimize()
                sec = time.perf_counter() - t0

                dist_opt, found = float("nan"), -1
                if tf.info.x_metric_valid:
                    dist_opt = tf.distance_to_nearest_optimum(res.x_best)
                    found = sum(
                        1 for o in tf.info.x_star
                        if np.linalg.norm(res.final_population - o, axis=1).min() <= TOL_X)
                out.write(",".join([
                    lang, tf.info.name.lower(), str(dim), str(int(shifted)), str(a.n_c),
                    num(a.alpha), num(a.br), str(r), str(seed), num(res.f_best),
                    str(res.n_iterations), str(res.t_end), str(res.n_evaluations), num(sec),
                    num(dist_opt), str(found), str(len(tf.info.x_star))]) + "\n")
    if a.out:
        out.close()


if __name__ == "__main__":
    main()
