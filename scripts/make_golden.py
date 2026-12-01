"""
Генератор контрольных значений тестовых функций -> tests/golden/golden.csv.
Точки задаются без ГСЧ (формулы в spec/functions.md), чтобы реализации на C++ и Java
могли воспроизвести те же значения.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from functions import FUNCTION_REGISTRY, get_function

DIMS = [2, 5]
PHI = 0.6180339887498949


def sample_points(tf) -> list[np.ndarray]:
    """Детерминированный набор точек для функции tf."""
    lo, hi = tf.info.bounds
    n = tf.dim
    pts = [tf.info.x_star[0].copy(), np.zeros(n), np.ones(n)]
    for j in range(1, 11):
        x = np.empty(n)
        for i in range(n):
            v = PHI * (j * n + i + 1)
            x[i] = lo + (hi - lo) * (v - math.floor(v))
        pts.append(x)
    return [p for p in pts if tf.is_feasible(p)]


def main() -> None:
    out = PROJECT_ROOT / "tests" / "golden" / "golden.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["func", "dim", "shifted", "x", "f"])
        for name, cls in FUNCTION_REGISTRY.items():
            for dim in DIMS:
                for shifted in (0, 1):
                    if shifted and not cls.SUPPORTS_SHIFT:
                        continue
                    try:
                        tf = get_function(name, dim, shifted=bool(shifted))
                    except ValueError:
                        continue
                    for x in sample_points(tf):
                        w.writerow([name, dim, shifted,
                                    ";".join(repr(float(v)) for v in x),
                                    repr(tf(x))])
                        n_rows += 1
    print(f"Saved {out} ({n_rows} rows)")


if __name__ == "__main__":
    main()
