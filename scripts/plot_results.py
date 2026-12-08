"""Графики для отчёта (аналог рис. 4.1-4.3 книги + сравнение со случайным поиском)"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12})

COLORS = {2: "#1f77b4", 4: "#ff7f0e", 6: "#2ca02c", 8: "#d62728", 10: "#9467bd"}
MARKERS = {2: "o", 4: "s", 6: "^", 8: "D", 10: "v"}

STR_COLS = {"func", "param"}
INT_COLS = {"dim"}

PARAMS = ["n_c", "alpha", "br"]
PARAM_LABEL = {"n_c": "Число клонов $n_c$", "alpha": "Коэффициент мутации α",
               "br": "Коэффициент сжатия $b_r$"}
PARAM_SHORT = {"n_c": "$n_c$", "alpha": "α", "br": "$b_r$"}

BASE_N_C = 100  # строка n_c = 100 - это конфигурация по умолчанию (α = 0.04, br = 0)
FIG_SUFFIX = ""  # для файлов, отличных от experiment.csv, добавляется к имени картинки
FUNC_ORDER = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
              "levy", "schwefel", "step", "himmelblau"]


def load_data(filename: str = "experiment.csv") -> Dict[str, List]:
    """Читает CSV из results/ (или по абсолютному пути)."""
    path = Path(filename)
    if not path.is_absolute():
        path = PROJECT_ROOT / "results" / filename
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Запустите run_experiment.py")

    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} пуст")

    data: Dict[str, List] = {k: [] for k in rows[0]}
    for row in rows:
        for k, v in row.items():
            if k in STR_COLS:
                data[k].append(v)
            elif k in INT_COLS:
                data[k].append(int(v))
            else:
                data[k].append(float(v))
    if "t_end_mean" not in data:
        raise ValueError("В CSV нет столбца t_end_mean: файл старой схемы, перезапустите run_experiment.py")
    return data


def filter_data(data: Dict[str, List], **criteria) -> Dict[str, List]:
    mask = np.ones(len(data["func"]), dtype=bool)
    for key, val in criteria.items():
        mask &= np.array(data[key]) == val
    return {k: [v for v, m in zip(data[k], mask) if m] for k in data}


def fmt_value(param: str, v: float) -> str:
    """Подпись значения параметра: n_c - целое, остальные - кратчайшая запись."""
    return f"{int(v)}" if param == "n_c" else f"{v:g}"


def functions_in(data: Dict[str, List]) -> List[str]:
    present = set(data["func"])
    return [f for f in FUNC_ORDER if f in present] + sorted(present - set(FUNC_ORDER))


def save_figure(fig: plt.Figure, name: str) -> None:
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}{FIG_SUFFIX}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}{FIG_SUFFIX}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"   {name}{FIG_SUFFIX}.png/pdf")


def plot_dependence(data: Dict[str, List], func_name: str, param: str) -> None:
    sub = filter_data(data, func=func_name, param=param)
    if not sub["func"]:
        print(f"   нет данных {func_name}/{param}")
        return

    vals = sorted(set(sub["value"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    short = PARAM_SHORT[param]

    for dim in sorted(set(sub["dim"])):
        d = filter_data(sub, dim=dim)
        order = np.argsort(d["value"])
        v = np.array(d["value"], dtype=float)[order]
        # br меняется в широком диапазоне (0.05 ... 2) - откладываем значения равномерно
        x = np.array([vals.index(t) for t in v]) if param == "br" else v
        kw = dict(marker=MARKERS.get(dim, "o"),
                  color=COLORS.get(dim, None),
                  label=f"|X|={dim}", linewidth=2, markersize=6)

        axes[0].plot(x, np.array(d["t_end_mean"])[order], **kw)
        axes[1].plot(x, np.array(d["n_eval_mean"])[order] / 1000, **kw)
        axes[2].plot(x, np.array(d["f_best_min"])[order], **kw)

    specs = [
        ("Среднее число итераций $t_{end}$", f"(а) $t_{{end}}$ от {short}", False),
        ("Среднее число испытаний $n_f$ (тыс.)", f"(б) $n_f$ от {short}", False),
        ("Лучшее достигнутое $\\tilde{f}^*$", f"(в) $\\tilde{{f}}^*$ от {short}", True),
    ]
    for ax, (ylabel, title, log) in zip(axes, specs):
        ax.set_xlabel(PARAM_LABEL[param])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        if log:
            ax.set_yscale("log")
        if param == "br":
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([fmt_value(param, t) for t in vals])
        elif param == "n_c":
            ax.set_xticks(vals)
            ax.set_xticklabels([fmt_value(param, t) for t in vals])

    fig.suptitle(f"{func_name.capitalize()}: зависимость критериев от {short}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, f"{func_name}_dependence_on_{param}")


def reliability_column(sub: Dict[str, List]) -> tuple[str, str]:
    """Для функций с точкой оптимума - надёжность по x, иначе (Step) - по f."""
    if "reliability_x" in sub and not np.all(np.isnan(sub["reliability_x"])):
        return "reliability_x", "по $x$ (≤ 0.05)"
    return "reliability", "по $f$ (< 1e-3)"


def plot_reliability_heatmap(data: Dict[str, List], func_name: str) -> None:
    present = [p for p in PARAMS if filter_data(data, func=func_name, param=p)["func"]]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(6.5 * len(present), 5), squeeze=False)
    axes = axes[0]
    metric_note = ""

    for ax, param in zip(axes, present):
        sub = filter_data(data, func=func_name, param=param)
        column, metric_note = reliability_column(sub)

        dims = sorted(set(sub["dim"]))
        vals = sorted(set(sub["value"]))
        lookup = {(d, v): r for d, v, r in zip(sub["dim"], sub["value"], sub[column])}
        matrix = np.array([[lookup.get((d, v), np.nan) for v in vals] for d in dims])

        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(vals)), [fmt_value(param, v) for v in vals])
        ax.set_yticks(range(len(dims)), [str(d) for d in dims])
        ax.set_xlabel(PARAM_LABEL[param])
        ax.set_ylabel("Размерность |X|")
        ax.set_title(f"Надёжность vs {PARAM_SHORT[param]}")
        ax.grid(False)

        for i in range(len(dims)):
            for j in range(len(vals)):
                if not np.isnan(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                            color="black" if matrix[i, j] < 0.6 else "white", fontsize=9)
        fig.colorbar(im, ax=ax, label="Reliability")

    fig.suptitle(f"{func_name.capitalize()}: тепловая карта надёжности, {metric_note}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, f"{func_name}_reliability_heatmap")


def plot_rs_comparison(data: Dict[str, List]) -> None:
    """AIS (n_c = 100, α = 0.04, br = 0) против случайного поиска с тем же бюджетом испытаний."""
    funcs = [f for f in functions_in(data)
             if filter_data(data, func=f, param="random_search")["func"]]
    if not funcs:
        print("   нет строк random_search - пропускаю сравнение с RS")
        return

    ncols = 3
    nrows = int(np.ceil(len(funcs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows), squeeze=False)

    for ax, func in zip(axes.ravel(), funcs):
        ais = filter_data(data, func=func, param="n_c", value=float(BASE_N_C))
        rs = filter_data(data, func=func, param="random_search")
        for src, name, color in [(ais, "AIS", "#1f77b4"), (rs, "RS", "#d62728")]:
            order = np.argsort(src["dim"])
            dims = np.array(src["dim"])[order]
            med = np.maximum(np.array(src["f_best_median"])[order], 1e-12)
            best = np.maximum(np.array(src["f_best_min"])[order], 1e-12)
            ax.plot(dims, med, marker="o", color=color, lw=2, label=f"{name}, медиана")
            ax.plot(dims, best, marker="s", color=color, lw=1.5, ls="--", label=f"{name}, min")
        ax.set_yscale("log")
        ax.set_xticks(sorted(set(ais["dim"])))
        ax.set_title(func)
        ax.set_xlabel("Размерность |X|")
        ax.set_ylabel("$f^*$")
        ax.grid(True, alpha=0.3, which="both")
    for ax in axes.ravel()[len(funcs):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)

    fig.suptitle("AIS и случайный поиск при одинаковом числе испытаний",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "ais_vs_random_search")


def main() -> None:
    global FIG_SUFFIX
    filename = sys.argv[1] if len(sys.argv) > 1 else "experiment.csv"
    stem = Path(filename).stem
    FIG_SUFFIX = "" if stem == "experiment" else "_" + stem.replace("experiment_", "")
    print(f"Загрузка {filename} ...")
    data = load_data(filename)
    print(f" {len(data['func'])} строк\n")

    for func in functions_in(data):
        print(f"{func.capitalize()}:")
        for param in PARAMS:
            plot_dependence(data, func, param)
        plot_reliability_heatmap(data, func)

    print("\nСравнение с RS:")
    plot_rs_comparison(data)
    print("\nresults/figures/")


if __name__ == "__main__":
    main()
