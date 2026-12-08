"""
Сводка эксперимента (results/experiment.csv): сопоставление с выводами книги, влияние параметров,
сравнение со случайным поиском.

    python scripts/summarize_experiment.py [experiment.csv]

Результат: results/<имя файла>_report.md (готовые таблицы для RESULTS.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"

FUNC_ORDER = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
              "levy", "schwefel", "step", "himmelblau"]
BASE_N_C = 100  # строка n_c = 100 - конфигурация по умолчанию (α = 0.04, br = 0)

np.seterr(divide="ignore", invalid="ignore")  # у Step t_end = 0 (улучшений нет) - отношения дают nan


def md_table(df: pd.DataFrame, fmt: dict | None = None, default: str = "{:.3g}") -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if np.isnan(v) else fmt.get(c, default).format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def geo_mean(x: pd.Series) -> float:
    x = x[(x > 0) & np.isfinite(x)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # надёжность по x, а для функций без точки оптимума (Step) - по f
    df["rel"] = df["reliability_x"].where(df["reliability_x"].notna(), df["reliability"])
    df["func"] = pd.Categorical(df["func"], FUNC_ORDER, ordered=True)
    return df


def ratio_by_function(df: pd.DataFrame, param: str, v_num: float, v_den: float, col: str) -> pd.DataFrame:
    """Отношение col(v_num)/col(v_den) по размерностям; для каждой функции - среднее геометрическое и диапазон."""
    sub = df[df["param"] == param]
    a = sub[sub["value"] == v_num].set_index(["func", "dim"])[col]
    b = sub[sub["value"] == v_den].set_index(["func", "dim"])[col]
    r = (a / b).replace([np.inf, -np.inf], np.nan).dropna()
    g = r.groupby(level=0, observed=True)
    out = pd.DataFrame({"среднее": g.apply(geo_mean), "min": g.min(), "max": g.max()})
    return out


def scaling_with_dim(df: pd.DataFrame) -> pd.DataFrame:
    base = df[(df["param"] == "n_c") & (df["value"] == BASE_N_C)]
    rows = []
    for func, g in base.groupby("func", observed=True):
        g = g.set_index("dim")
        if 2 not in g.index or 10 not in g.index:
            continue
        rows.append({
            "func": func,
            "t_end: n=10 / n=2": g.loc[10, "t_end_mean"] / g.loc[2, "t_end_mean"],
            "n_f: n=10 / n=2": g.loc[10, "n_eval_mean"] / g.loc[2, "n_eval_mean"],
            "f* min, n=2": g.loc[2, "f_best_min"],
            "f* min, n=10": g.loc[10, "f_best_min"],
        })
    return pd.DataFrame(rows)


def ratio_table(df: pd.DataFrame, param: str, v_num: float, v_den: float) -> pd.DataFrame:
    tn = ratio_by_function(df, param, v_num, v_den, "n_eval_mean")
    te = ratio_by_function(df, param, v_num, v_den, "t_end_mean")
    out = pd.DataFrame({
        "func": tn.index,
        "n_f, среднее": tn["среднее"].to_numpy(), "n_f, min": tn["min"].to_numpy(), "n_f, max": tn["max"].to_numpy(),
        "t_end, среднее": te["среднее"].reindex(tn.index).to_numpy(),
        "t_end, min": te["min"].reindex(tn.index).to_numpy(), "t_end, max": te["max"].reindex(tn.index).to_numpy(),
    })
    return out.reset_index(drop=True)


def br_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sub = df[df["param"] == "br"]
    rel = sub.pivot_table(index="func", columns="value", values="rel", aggfunc="mean", observed=True)
    rel.columns = [f"br={c:g}" for c in rel.columns]

    def vs_zero(col: str) -> pd.DataFrame:
        a = sub.set_index(["func", "dim", "value"])[col].unstack("value")
        r = a.div(a[0.0], axis=0).drop(columns=[0.0])
        r = r.replace([np.inf, -np.inf], np.nan)
        g = r.groupby(level=0, observed=True).agg(geo_mean)
        g.columns = [f"br={c:g}" for c in g.columns]
        return g

    return rel.reset_index(), vs_zero("f_best_median").reset_index(), vs_zero("n_eval_mean").reset_index()


def best_single_change(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Лучшее изменение одного параметра относительно конфигурации по умолчанию."""
    sweeps = df[df["param"].isin(["n_c", "alpha", "br"])]
    base = sweeps[(sweeps["param"] == "n_c") & (sweeps["value"] == BASE_N_C)].set_index(["func", "dim"])
    rows_rel, rows_f = [], []
    for (func, dim), g in sweeps.groupby(["func", "dim"], observed=True):
        b = base.loc[(func, dim)]
        best_r = g.loc[g["rel"].idxmax()]
        if best_r["rel"] - b["rel"] >= 0.1:
            rows_rel.append({"func": func, "dim": dim, "rel (по умолч.)": b["rel"], "rel (лучшая)": best_r["rel"],
                             "параметр": best_r["param"], "значение": best_r["value"]})
        best_f = g.loc[g["f_best_median"].idxmin()]
        if b["f_best_median"] > 0 and best_f["f_best_median"] > 0:
            gain = b["f_best_median"] / best_f["f_best_median"]
            if gain >= 2 and b["rel"] < 0.9:
                rows_f.append({"func": func, "dim": dim, "медиана f* (по умолч.)": b["f_best_median"],
                               "медиана f* (лучшая)": best_f["f_best_median"], "выигрыш, раз": gain,
                               "параметр": best_f["param"], "значение": best_f["value"]})
    return pd.DataFrame(rows_rel), pd.DataFrame(rows_f)


def rs_table(df: pd.DataFrame) -> pd.DataFrame:
    ais = df[(df["param"] == "n_c") & (df["value"] == BASE_N_C)].set_index(["func", "dim"])
    rs = df[df["param"] == "random_search"].set_index(["func", "dim"])
    idx = ais.index.intersection(rs.index)
    t = pd.DataFrame({
        "n_f": rs.loc[idx, "value"],
        "AIS: rel": ais.loc[idx, "rel"], "RS: rel": rs.loc[idx, "rel"],
        "AIS: медиана f*": ais.loc[idx, "f_best_median"], "RS: медиана f*": rs.loc[idx, "f_best_median"],
        "AIS: min f*": ais.loc[idx, "f_best_min"], "RS: min f*": rs.loc[idx, "f_best_min"],
    })
    t["RS/AIS (медиана)"] = t["RS: медиана f*"] / t["AIS: медиана f*"]
    return t.reset_index().sort_values(["func", "dim"])


def build_report(df: pd.DataFrame, title: str) -> str:
    n_runs = int(df["n_runs"].iloc[0]) if "n_runs" in df else "?"
    shifted = bool(df["shifted"].iloc[0]) if "shifted" in df else False
    L = [f"# Сводка эксперимента: {title}", "",
         f"Стартов на конфигурацию: {n_runs}; сдвиг оптимума: {'да' if shifted else 'нет'}; "
         f"базовая конфигурация: n_c = {BASE_N_C}, α = 0.04, br = 0. "
         "Надёжность `rel` - доля стартов, попавших в радиус 0.05 от оптимума (для Step - с f* < 1e-3).", ""]

    L += ["## 1. Рост затрат и ошибки с размерностью (книга: t_end ~ ×10, n_f ~ ×5, f* хуже более чем в 10 раз)", "",
          md_table(scaling_with_dim(df), default="{:.3g}"), ""]

    L += ["## 2. Влияние числа клонов n_c: отношение n_c = 200 к n_c = 50",
          "(книга: n_f растёт в 2-5 раз, t_end зависит слабо)", "",
          md_table(ratio_table(df, "n_c", 200, 50), default="{:.2f}"), ""]

    L += ["## 3. Влияние коэффициента мутации α: отношение α = 0.02 к α = 0.08",
          "(книга: сильная зависимость, n_f и t_end убывают с ростом α в 2-5 раз)", "",
          md_table(ratio_table(df, "alpha", 0.02, 0.08), default="{:.2f}"), ""]

    if (df["param"] == "br").any():
        rel, fmed, nf = br_tables(df)
        L += ["## 4. Влияние коэффициента сжатия br", "",
              "Надёжность, среднее по размерностям:", "", md_table(rel, default="{:.2f}"), "",
              "Медиана f* относительно br = 0 (среднее геометрическое по размерностям; < 1 - лучше).",
              "Для задач, решаемых с надёжностью ≈1 (Химмельблау, Rosenbrock n = 2), отношение отражает точность",
              "в момент остановки (≈1e-7 против ≈1e-6), а не качество решения:", "",
              md_table(fmed, default="{:.2f}"), "",
              "Число испытаний n_f относительно br = 0:", "", md_table(nf, default="{:.2f}"), ""]

    imp_rel, imp_f = best_single_change(df)
    L += ["## 5. Что даёт изменение одного параметра", ""]
    if len(imp_rel):
        L += ["Случаи, где надёжность растёт не менее чем на 0.1 относительно конфигурации по умолчанию:", "",
              md_table(imp_rel, {"значение": "{:g}"}, "{:.2f}"), ""]
    else:
        L += ["Ни один из рассмотренных параметров не поднимает надёжность на 0.1 и более.", ""]
    if len(imp_f):
        L += ["Случаи, где медиана f* улучшается не менее чем в 2 раза (при надёжности по умолчанию < 0.9):", "",
              md_table(imp_f.sort_values("выигрыш, раз", ascending=False).head(20), {"значение": "{:g}"}, "{:.3g}"), ""]

    if (df["param"] == "random_search").any():
        rs = rs_table(df)
        wins = int((rs["RS/AIS (медиана)"] > 1).sum())
        L += ["## 6. AIS и случайный поиск при одинаковом числе испытаний", "",
              f"Медиана f* у AIS меньше, чем у RS, в {wins} из {len(rs)} случаев.", "",
              md_table(rs, {"n_f": "{:.0f}"}, "{:.3g}"), ""]
    return "\n".join(L)


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "experiment.csv"
    path = Path(name) if Path(name).is_absolute() else RESULTS / name
    df = load(path)
    out = RESULTS / f"{path.stem}_report.md"
    out.write_text(build_report(df, path.name), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
