"""
Воспроизведение табл. 4.1 книги: точность алгоритма для двумерных задач.

Для каждой строки таблицы (функция, n_c, alpha, br) выполняется мультистарт (30 стартов), как в книге
берётся лучший старт по f*. Дополнительно для функций с несколькими минимумами (Химмельблау) считается,
к какому из минимумов сошёлся каждый старт.

    python scripts/reproduce_table41.py [--runs 30] [--seed-base 0]

Результат: таблица в консоли, results/table41.csv и results/table41.md.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import get_function
from ais import AISConfig, ImmuneNetworkOptimizer

TOL_X = 0.05  # радиус «попадания» в оптимум

# функция, n_c, alpha, br, f~* из таблицы 4.1 книги
CASES = [
    ("rosenbrock", 50, 0.02, 0.05, 2.14e-8),
    ("himmelblau", 50, 0.02, 0.05, 5.73e-8),
    ("himmelblau", 50, 0.02, 0.10, 7.77e-8),
    ("himmelblau", 50, 0.02, 0.20, 1.91e-8),
    ("himmelblau", 100, 0.02, 0.20, 4.00e-8),
    ("rastrigin", 50, 0.02, 0.05, 1.22e-7),
]


def fmt_point(x: np.ndarray) -> str:
    return "(" + "; ".join(f"{v:.5f}" for v in x) + ")"


def run_case(fname: str, n_c: int, alpha: float, br: float, n_runs: int, seed_base: int) -> dict:
    tf = get_function(fname, 2)
    xs, fs = [], []
    for r in range(n_runs):
        cfg = AISConfig(n_clones=n_c, alpha=alpha, br=br, seed=seed_base + r)
        res = ImmuneNetworkOptimizer(tf, cfg).optimize()
        xs.append(res.x_best)
        fs.append(res.f_best)
    xs, fs = np.array(xs), np.array(fs)

    best = int(np.argmin(fs))
    optima = tf.info.x_star
    nearest = int(np.argmin(tf.distances_to_optima(xs[best])))
    # к какому минимуму сошёлся каждый старт (None - ни к одному в радиусе TOL_X)
    labels = []
    for x in xs:
        d = tf.distances_to_optima(x)
        k = int(np.argmin(d))
        labels.append(k if d[k] <= TOL_X else None)
    counts = [sum(1 for l in labels if l == k) for k in range(len(optima))]
    return {
        "func": fname, "n_c": n_c, "alpha": alpha, "br": br,
        "f_min": float(fs.min()), "f_median": float(np.median(fs)),
        "x_best": fmt_point(xs[best]),
        "x_star": fmt_point(optima[nearest]),
        "reliability_x": float(np.mean([l is not None for l in labels])),
        "counts": counts,
        "optima": [fmt_point(o) for o in optima],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=0)
    args = ap.parse_args()

    out_rows, md = [], [
        "| Функция | n_c | α | br | f* (книга) | f* (min по стартам) | f* (медиана) | X* (лучший старт) | Ближайший минимум | Доля стартов в минимуме |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    himmelblau_counts: dict[tuple, list[int]] = {}
    optima_labels: list[str] = []

    for fname, n_c, alpha, br, f_book in CASES:
        r = run_case(fname, n_c, alpha, br, args.runs, args.seed_base)
        r["f_book"] = f_book
        out_rows.append(r)
        md.append(f"| {fname} | {n_c} | {alpha} | {br} | {f_book:.2e} | {r['f_min']:.2e} | "
                  f"{r['f_median']:.2e} | {r['x_best']} | {r['x_star']} | {r['reliability_x']:.2f} |")
        if fname == "himmelblau":
            himmelblau_counts[(n_c, alpha, br)] = r["counts"]
            optima_labels = r["optima"]

    md.append("")
    if himmelblau_counts:
        md += [f"Химмельблау: число стартов (из {args.runs}), сошедшихся к каждому минимуму "
               f"(радиус {TOL_X}); остальные сошлись в другое место.", "",
               "| n_c | α | br | " + " | ".join(optima_labels) + " |",
               "|---|---|---|" + "---|" * len(optima_labels)]
        for (n_c, alpha, br), counts in himmelblau_counts.items():
            md.append(f"| {n_c} | {alpha} | {br} | " + " | ".join(str(c) for c in counts) + " |")

    text = "\n".join(md)
    print(text)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "table41.md").write_text(text + "\n", encoding="utf-8")
    with open(results_dir / "table41.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["func", "n_c", "alpha", "br", "f_book", "f_min", "f_median", "x_best",
                    "x_star", "reliability_x", "counts_per_optimum"])
        for r in out_rows:
            w.writerow([r["func"], r["n_c"], r["alpha"], r["br"], r["f_book"], r["f_min"],
                        r["f_median"], r["x_best"], r["x_star"], r["reliability_x"],
                        ";".join(str(c) for c in r["counts"])])
    print(f"\nSaved {results_dir / 'table41.md'} and table41.csv")


if __name__ == "__main__":
    main()
