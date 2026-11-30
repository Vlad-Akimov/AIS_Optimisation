"""
Сравнение реализаций (Python, C++, Java): запуск мультистарта и сбор результатов.

Что делает:
  1. (опционально, --build) собирает C++ и Java;
  2. по очереди запускает Python (NumPy), Python (по одному антителу), C++ и Java на одной сетке
     функций/размерностей; запуски идут ПОСЛЕДОВАТЕЛЬНО, чтобы не искажать время;
  3. объединяет результаты в results/lang_runs.csv, окружение записывает в results/lang_env.json.

Дальше: python scripts/compare_langs.py

Примеры:
    python scripts/run_lang_benchmark.py --build --quick      # быстрая проверка
    python scripts/run_lang_benchmark.py --build              # полный прогон (30 стартов)
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LANG_DIR = RESULTS / "lang"


def find_cpp() -> Path | None:
    for p in ["cpp/ais_bench", "cpp/ais_bench.exe", "cpp/build/ais_bench",
              "cpp/build/Release/ais_bench.exe", "cpp/build/ais_bench.exe"]:
        if (ROOT / p).exists():
            return ROOT / p
    return None


def build_all() -> None:
    gpp = shutil.which("g++")
    if gpp:
        out = ROOT / "cpp" / "ais_bench"
        cmd = [gpp, "-O2", "-std=c++17", "-o", str(out), str(ROOT / "cpp" / "main.cpp")]
        print("[build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    else:
        print("[build] g++ не найден - пропускаю сборку C++ (соберите через CMake, см. cpp/README.md)")
    javac = shutil.which("javac")
    if javac:
        (ROOT / "java" / "out").mkdir(exist_ok=True)
        srcs = [str(ROOT / "java" / f) for f in ("TestFunction.java", "Ais.java", "Bench.java")]
        cmd = [javac, "-d", str(ROOT / "java" / "out"), *srcs]
        print("[build]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    else:
        print("[build] javac не найден - пропускаю сборку Java")


def first_line(cmd: list[str], stream: str = "stdout") -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        text = (r.stdout if stream == "stdout" else r.stderr) or r.stdout or r.stderr
        lines = [ln for ln in text.splitlines() if ln.strip() and "JAVA_TOOL_OPTIONS" not in ln]
        return lines[0].strip() if lines else ""
    except Exception:
        return ""


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment(cpp_path: Path | None) -> dict:
    import numpy
    env = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "logical_cpus": __import__("os").cpu_count(),
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "java": first_line(["java", "-version"], "stderr"),
        "gpp": first_line(["g++", "--version"]),
        "cpp_binary": str(cpp_path) if cpp_path else None,
        "cpp_flags": "-O2 -std=c++17",
    }
    return env


def run(cmd: list[str], label: str) -> None:
    print(f"[run] {label}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=ROOT)
    print(f"      done in {time.perf_counter() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--funcs", default="all")
    ap.add_argument("--dims", default="2,4,6,8,10")
    ap.add_argument("--runs", type=int, default=30, help="стартов для Python(NumPy), C++, Java")
    ap.add_argument("--loop-runs", type=int, default=5, help="стартов для медленного Python (по одному антителу)")
    ap.add_argument("--skip-loop", action="store_true", help="не запускать медленный Python-вариант")
    ap.add_argument("--warmup", type=int, default=3, help="прогревочных запусков на (функция, размерность)")
    ap.add_argument("--n_c", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.04)
    ap.add_argument("--br", type=float, default=0.0)
    ap.add_argument("--shifted", type=int, default=0)
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--build", action="store_true", help="собрать C++ и Java перед запуском")
    ap.add_argument("--quick", action="store_true", help="быстрая проверка: dim 2,4; 5 стартов")
    a = ap.parse_args()

    if a.quick:
        a.dims, a.runs, a.loop_runs = "2,4", 5, 2

    if a.build:
        build_all()
    cpp = find_cpp()
    java_ok = (ROOT / "java" / "out" / "Bench.class").exists() and shutil.which("java")
    if cpp is None or not java_ok:
        sys.exit("Не найдены сборки: "
                 + ("C++ " if cpp is None else "") + ("Java" if not java_ok else "")
                 + "\nЗапустите с --build или соберите вручную (cpp/README.md, java/README.md).")

    LANG_DIR.mkdir(parents=True, exist_ok=True)
    common = ["--funcs", a.funcs, "--dims", a.dims, "--n_c", str(a.n_c), "--alpha", str(a.alpha),
              "--br", str(a.br), "--shifted", str(a.shifted), "--seed_base", str(a.seed_base)]
    bench_py = str(ROOT / "scripts" / "bench_python.py")
    jobs = [
        ("python", [sys.executable, bench_py, *common, "--runs", str(a.runs), "--warmup", str(a.warmup),
                    "--out", str(LANG_DIR / "python.csv")]),
        ("cpp", [str(cpp), *common, "--runs", str(a.runs), "--warmup", str(a.warmup),
                 "--out", str(LANG_DIR / "cpp.csv")]),
        ("java", ["java", "-cp", str(ROOT / "java" / "out"), "Bench", *common, "--runs", str(a.runs),
                  "--warmup", str(a.warmup), "--out", str(LANG_DIR / "java.csv")]),
    ]
    if not a.skip_loop:
        jobs.append(("python_loop", [sys.executable, bench_py, *common, "--impl", "loop",
                                     "--runs", str(a.loop_runs), "--warmup", "0",
                                     "--out", str(LANG_DIR / "python_loop.csv")]))

    print("Закройте тяжёлые программы: время замеряется, запуски идут последовательно.\n", flush=True)
    for label, cmd in jobs:
        run(cmd, label)

    frames = [pd.read_csv(LANG_DIR / f"{label}.csv") for label, _ in jobs]
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(RESULTS / "lang_runs.csv", index=False)
    env = environment(cpp)
    env["grid"] = {"funcs": a.funcs, "dims": a.dims, "runs": a.runs, "loop_runs": a.loop_runs,
                   "warmup": a.warmup, "n_c": a.n_c, "alpha": a.alpha, "br": a.br, "shifted": a.shifted}
    (RESULTS / "lang_env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {RESULTS / 'lang_runs.csv'} ({len(merged)} rows) and lang_env.json")


if __name__ == "__main__":
    main()
