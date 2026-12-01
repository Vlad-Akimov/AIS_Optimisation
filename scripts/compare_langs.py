"""
Анализ сравнения реализаций (Python, C++, Java) по results/lang_runs.csv.

Выход:
  results/lang_summary.csv      - сводка по (функция, размерность, язык)
  results/lang_equivalence.csv  - тесты Манна–Уитни между языками (f_best, n_evaluations)
  results/lang_report.md        - готовые таблицы и выводы для отчёта
  results/figures/lang_*.png    - графики

Запуск:  python scripts/compare_langs.py [--box-dim 4] [--no-plots]
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"

TOL_F = 1e-3     # допуск успеха по значению функции
TOL_X = 0.05     # допуск успеха по расстоянию до оптимума
ALPHA = 0.05

LANGS = ["python", "python_loop", "cpp", "java"]
MAIN = ["python", "cpp", "java"]
LABEL = {"python": "Python (NumPy)", "python_loop": "Python (цикл)", "cpp": "C++", "java": "Java"}
COLOR = {"python": "#3776ab", "python_loop": "#9ab8d6", "cpp": "#d9534f", "java": "#e08a00"}
FUNC_ORDER = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
              "levy", "schwefel", "step", "himmelblau"]


# ---------------------------------------------------------------- данные

def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["us_per_eval"] = df["time_s"] / df["n_evaluations"] * 1e6
    df["succ_f"] = (df["f_best"] < TOL_F).astype(float)
    df["succ_x"] = np.where(df["dist_opt"].isna(), np.nan, (df["dist_opt"] <= TOL_X).astype(float))
    df["found"] = df["optima_found"].where(df["optima_found"] >= 0)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["func", "dim", "lang"])
    s = g.agg(
        n_runs=("run", "count"),
        f_med=("f_best", "median"), f_min=("f_best", "min"), f_mean=("f_best", "mean"),
        rel_f=("succ_f", "mean"), rel_x=("succ_x", "mean"), found=("found", "mean"),
        nf_mean=("n_evaluations", "mean"),
        t_med_ms=("time_s", lambda x: x.median() * 1000.0),
        us_eval=("us_per_eval", "median"),
    ).reset_index()
    s["func"] = pd.Categorical(s["func"], FUNC_ORDER, ordered=True)
    return s.sort_values(["func", "dim", "lang"]).reset_index(drop=True)


def mw_p(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(np.concatenate([x, y])) == 0:
        return 1.0
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def holm(p: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Поправка Холма: булев вектор «гипотеза отвергнута»."""
    order = np.argsort(p)
    m = len(p)
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject


def equivalence(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (func, dim), g in df[df["lang"].isin(MAIN)].groupby(["func", "dim"]):
        for a, b in combinations(MAIN, 2):
            xa, xb = g[g["lang"] == a], g[g["lang"] == b]
            if len(xa) < 3 or len(xb) < 3:
                continue
            for metric in ("f_best", "n_evaluations"):
                rows.append({
                    "func": func, "dim": dim, "pair": f"{a} vs {b}", "metric": metric,
                    "n_a": len(xa), "n_b": len(xb),
                    "median_a": xa[metric].median(), "median_b": xb[metric].median(),
                    "p": mw_p(xa[metric], xb[metric]),
                })
    eq = pd.DataFrame(rows)
    if len(eq):
        eq["holm_reject"] = holm(eq["p"].to_numpy())
    return eq


# ---------------------------------------------------------------- markdown

def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if np.isnan(v) else fmt.get(c, "{:.3g}").format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def time_table(s: pd.DataFrame) -> pd.DataFrame:
    piv = s.pivot_table(index=["func", "dim"], columns="lang", values="t_med_ms", observed=True)
    t = pd.DataFrame(index=piv.index)
    for lang in LANGS:
        if lang in piv:
            t[LABEL[lang] + ", мс"] = piv[lang]
    if "cpp" in piv:
        if "python" in piv:
            t["Python/C++"] = piv["python"] / piv["cpp"]
        if "java" in piv:
            t["Java/C++"] = piv["java"] / piv["cpp"]
        if "python_loop" in piv:
            t["Python(цикл)/C++"] = piv["python_loop"] / piv["cpp"]
    return t.reset_index()


def quality_table(s: pd.DataFrame) -> pd.DataFrame:
    base = s[s["lang"].isin(MAIN)]
    f = base.pivot_table(index=["func", "dim"], columns="lang", values="f_med", observed=True)
    r = base.pivot_table(index=["func", "dim"], columns="lang", values="rel_f", observed=True)
    t = pd.DataFrame(index=f.index)
    for lang in MAIN:
        if lang in f:
            t["f мед., " + LABEL[lang]] = f[lang]
    for lang in MAIN:
        if lang in r:
            t["надёжн., " + LABEL[lang]] = r[lang]
    return t.reset_index()


def geo_mean_ratios(s: pd.DataFrame) -> dict:
    piv = s.pivot_table(index=["func", "dim"], columns="lang", values="t_med_ms", observed=True)
    res = {}
    if "cpp" in piv:
        for lang in LANGS:
            if lang != "cpp" and lang in piv:
                r = (piv[lang] / piv["cpp"]).dropna()
                if len(r):
                    res[lang] = float(np.exp(np.log(r).mean()))
    return res


def loop_vs_numpy(df: pd.DataFrame) -> str | None:
    a, b = df[df["lang"] == "python"], df[df["lang"] == "python_loop"]
    if a.empty or b.empty:
        return None
    m = a.merge(b, on=["func", "dim", "run"], suffixes=("_np", "_loop"))
    if m.empty:
        return None
    same_nf = float((m["n_evaluations_np"] == m["n_evaluations_loop"]).mean())
    max_df = float((m["f_best_np"] - m["f_best_loop"]).abs().max())
    return (f"Python (NumPy) и Python (цикл) на одинаковых seed ({len(m)} стартов): "
            f"совпадение n_f - {same_nf:.1%}, максимум |Δf_best| = {max_df:.2e}. "
            f"Алгоритм и ГСЧ одни и те же, отличается только способ вычисления функции.")


# ---------------------------------------------------------------- графики

def _funcs_present(df: pd.DataFrame) -> list[str]:
    return [f for f in FUNC_ORDER if f in set(df["func"])]


def plot_time_vs_dim(df: pd.DataFrame, path: Path) -> None:
    funcs = _funcs_present(df)
    ncols = 3
    nrows = int(np.ceil(len(funcs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False)
    for ax, func in zip(axes.ravel(), funcs):
        for lang in LANGS:
            sub = df[(df["func"] == func) & (df["lang"] == lang)]
            if sub.empty:
                continue
            dims = sorted(sub["dim"].unique())
            q = [sub[sub["dim"] == d]["time_s"] * 1000 for d in dims]
            med = np.array([x.median() for x in q])
            ax.plot(dims, med, marker="o", ms=4, color=COLOR[lang], label=LABEL[lang])
            if lang in MAIN and len(dims) > 1:
                ax.fill_between(dims, [x.quantile(0.25) for x in q], [x.quantile(0.75) for x in q],
                                color=COLOR[lang], alpha=0.15)
        ax.set_yscale("log")
        ax.set_xticks(sorted(df[df["func"] == func]["dim"].unique()))
        ax.set_title(func)
        ax.set_xlabel("размерность n")
        ax.set_ylabel("время старта, мс")
        ax.grid(alpha=0.3, which="both")
    for ax in axes.ravel()[len(funcs):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Время одного старта (медиана и межквартильный размах)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_time_per_eval(s: pd.DataFrame, path: Path) -> None:
    funcs = [f for f in FUNC_ORDER if f in set(s["func"])]
    langs = [l for l in LANGS if l in set(s["lang"])]
    x = np.arange(len(funcs))
    w = 0.8 / len(langs)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k, lang in enumerate(langs):
        vals = []
        for func in funcs:
            sub = s[(s["func"] == func) & (s["lang"] == lang)]
            vals.append(sub.loc[sub["dim"].idxmax(), "us_eval"] if len(sub) else np.nan)
        ax.bar(x + k * w - 0.4 + w / 2, vals, w, color=COLOR[lang], label=LABEL[lang])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(funcs, rotation=20)
    ax.set_ylabel("мкс на одно вычисление функции")
    ax.set_title("Полное время на одно испытание (при максимальной размерности для функции)")
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_quality_boxes(df: pd.DataFrame, box_dim: int, path: Path) -> None:
    funcs = _funcs_present(df)
    ncols = 3
    nrows = int(np.ceil(len(funcs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False)
    for ax, func in zip(axes.ravel(), funcs):
        dims = sorted(df[df["func"] == func]["dim"].unique())
        d = box_dim if box_dim in dims else min(dims, key=lambda v: abs(v - box_dim))
        data, labels = [], []
        for lang in MAIN:
            v = df[(df["func"] == func) & (df["dim"] == d) & (df["lang"] == lang)]["f_best"]
            if len(v):
                data.append(v.to_numpy())
                labels.append(LABEL[lang])
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_title(f"{func}, n={d}")
        ax.set_ylabel("f*")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(funcs):]:
        ax.axis("off")
    fig.suptitle("Распределение лучшего значения f* по стартам")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pvalues(eq: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(eq["p"], bins=np.linspace(0, 1, 11), color="#6c8ebf", edgecolor="white")
    ax.axhline(len(eq) / 10, color="k", ls="--", lw=1, label="ожидание при равенстве алгоритмов")
    ax.set_xlabel("p-value (Манн–Уитни)")
    ax.set_ylabel("число тестов")
    ax.set_title("Если реализации эквивалентны - p-values примерно равномерны")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- отчёт

def build_report(df, s, eq, env) -> str:
    L: list[str] = ["# Сравнение реализаций: Python, C++, Java", ""]
    if env:
        g = env.get("grid", {})
        L += ["## Условия эксперимента", "",
              f"- Платформа: {env.get('platform')}; CPU: {env.get('cpu')} ({env.get('logical_cpus')} лог. ядер)",
              f"- Python {env.get('python')}, NumPy {env.get('numpy')}",
              f"- C++: {env.get('gpp')} ({env.get('cpp_flags')})",
              f"- Java: {env.get('java')}",
              f"- Параметры алгоритма: n_c={g.get('n_c')}, α={g.get('alpha')}, br={g.get('br')}; "
              f"сдвиг оптимума: {'да' if g.get('shifted') else 'нет'}",
              f"- Стартов: {g.get('runs')} (Python-цикл: {g.get('loop_runs')}), прогрев: {g.get('warmup')} (Python-цикл без прогрева); "
              f"seed = 0…n−1 во всех языках", ""]

    L += ["## 1. Скорость", "",
          "Время одного старта (медиана по стартам), мс; в последних столбцах отношение к C++.", "",
          md_table(time_table(s), {c: "{:.3g}" for c in ["Python/C++", "Java/C++", "Python(цикл)/C++"]}), ""]
    gm = geo_mean_ratios(s)
    if gm:
        L += ["Среднее геометрическое отношения времени к C++ по всем (функция, размерность): "
              + ", ".join(f"{LABEL[k]} - ×{v:.1f}" for k, v in gm.items()) + ".", ""]

    L += ["## 2. Совпадение результатов", ""]
    if len(eq):
        m = len(eq)
        n05, n01 = int((eq["p"] < 0.05).sum()), int((eq["p"] < 0.01).sum())
        nh = int(eq["holm_reject"].sum())
        L += [f"Тест Манна–Уитни сравнивает распределения `f_best` и `n_evaluations` между парами языков "
              f"для каждой (функция, размерность): всего {m} тестов.", "",
              f"- p < 0.05: {n05} ({n05 / m:.1%}; при полной эквивалентности ожидается около 5%)",
              f"- p < 0.01: {n01} ({n01 / m:.1%}; ожидается около 1%)",
              f"- отвергнуто после поправки Холма (α = 0.05): **{nh}**", ""]
        if nh == 0:
            L += ["**Вывод:** статистически значимых различий между реализациями не обнаружено, то есть нет оснований считать, что реализации на разных языках ведут себя по-разному. "
                  "(Тесты не вполне независимы: метрики и размерности коррелируют; при малом числе стартов "
                  "мощность каждого теста невелика.)", ""]
        else:
            L += ["**Внимание:** найдены значимые различия - реализации нужно сверить:", "",
                  md_table(eq[eq["holm_reject"]][["func", "dim", "pair", "metric", "median_a", "median_b", "p"]]), ""]
        L += ["Наименьшие p-value:", "",
              md_table(eq.nsmallest(5, "p")[["func", "dim", "pair", "metric", "median_a", "median_b", "p"]]), ""]
    lv = loop_vs_numpy(df)
    if lv:
        L += [lv, ""]

    L += ["## 3. Качество решения", "",
          f"Медиана `f*` по стартам и надёжность (доля стартов с f* < {TOL_F:g}).", "",
          md_table(quality_table(s), {c: "{:.3g}" for c in quality_table(s).columns[2:]}), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-file", default=str(RESULTS / "lang_runs.csv"))
    ap.add_argument("--box-dim", type=int, default=4, help="размерность для boxplot")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    df = load(Path(a.runs_file))
    s = summarize(df)
    eq = equivalence(df)
    env_path = RESULTS / "lang_env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else None

    s.to_csv(RESULTS / "lang_summary.csv", index=False)
    eq.to_csv(RESULTS / "lang_equivalence.csv", index=False)
    (RESULTS / "lang_report.md").write_text(build_report(df, s, eq, env), encoding="utf-8")
    print("Saved lang_summary.csv, lang_equivalence.csv, lang_report.md")

    if not a.no_plots:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_time_vs_dim(df, FIG_DIR / "lang_time_vs_dim.png")
        plot_time_per_eval(s, FIG_DIR / "lang_time_per_eval.png")
        plot_quality_boxes(df, a.box_dim, FIG_DIR / "lang_quality_boxplots.png")
        if len(eq):
            plot_pvalues(eq, FIG_DIR / "lang_pvalues.png")
        print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
