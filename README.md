# AIS Optimization

Исследование упрощённой искусственной иммунной сети (AIS) для глобальной оптимизации.
Основа - глава 4 «Искусственные иммунные системы» из книги (фрагменты лежат в `data/article/`).
Алгоритм реализован на **Python, C++ и Java** и проверяется на наборе тестовых функций.

Что уже сделано и на чём остановились - в [status.md](STATUS.md).

## Структура

``` bash
spec/       спецификация алгоритма (ALGORITHM.md) и тестовых функций (functions.md) - общая для всех языков
src/        Python: ais.py (алгоритм), functions.py (функции), experiment.py (мультистарт и метрики)
scripts/    запускаемые скрипты (см. ниже)
tests/      unittest-тесты и golden/golden.csv - контрольные значения функций для всех языков
cpp/        реализация на C++17 (см. cpp/README.md)
java/       реализация на Java 11+ (см. java/README.md)
data/       вырезки из книги
results/    результаты экспериментов (в git не попадают)
```

## Установка

``` bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Python

Все команды выполняются из корня проекта.

``` bash
# тесты (14 штук: функции, алгоритм, br, метрики)
python -m unittest discover -s tests -v

# один запуск на Розенброке 2D
python scripts/run_single.py

# эксперимент по методике книги: зависимость от n_c, alpha, br и сравнение со случайным поиском
python scripts/run_experiment.py --quick                       # проверка за секунды
python scripts/run_experiment.py --functions all --runs 30 --jobs 8
python scripts/run_experiment.py --functions all --runs 30 --jobs 8 --shifted --out experiment_shifted.csv
# --jobs N - число параллельных процессов (качество результатов не зависит, time_mean при этом недостоверен)
# --params br --br-values 0 2 4 8 16 - только развёртка по br с собственной сеткой
# результат - results/experiment.csv

# воспроизведение табл. 4.1 книги (двумерные задачи, 30 стартов) -> results/table41.md
python scripts/reproduce_table41.py

# графики (аналог рис. 4.1-4.3 книги + сравнение с RS) -> results/figures/
python scripts/plot_results.py experiment.csv

# сводка для отчёта: влияние параметров, сопоставление с книгой, RS -> results/experiment_report.md
python scripts/summarize_experiment.py experiment.csv
```

Функции: `sphere, rosenbrock, rastrigin, ackley, griewank, levy, schwefel, step, himmelblau`
(формулы, границы и отличия от книги - в `spec/functions.md`).
Параметры алгоритма и методика эксперимента - в `spec/ALGORITHM.md`.

## C++ и Java

``` bash
# C++ (Linux / MinGW)
cd cpp && g++ -O2 -std=c++17 -o ais_bench main.cpp
./ais_bench --golden ../tests/golden/golden.csv                  # Windows PowerShell: .\ais_bench.exe ...

# Java
cd java && javac -d out TestFunction.java Ais.java Bench.java
java -cp out Bench --golden ../tests/golden/golden.csv
```

Обе программы принимают те же опции, что и `scripts/bench_python.py`
(`--funcs --dims --runs --n_c --alpha --br --shifted --seed_base --warmup --out`); подробности в README папок.

## Контрольные значения (golden)

`tests/golden/golden.csv` - значения функций в фиксированных точках. Каждая реализация обязана
их воспроизвести (погрешность до 1e-9). Файл создаётся командой `python scripts/make_golden.py`.

## Сравнение языков

``` bash
python scripts/run_lang_benchmark.py --build --quick     # быстрая проверка
python scripts/run_lang_benchmark.py --build             # полный прогон (последовательно, ~15–30 минут)
python scripts/compare_langs.py                          # таблицы, тесты Манна–Уитни, графики
```

Результаты: `results/lang_runs.csv` (сырые данные), `results/lang_summary.csv`,
`results/lang_equivalence.csv`, `results/lang_report.md` и графики `results/figures/lang_*.png`.
Для честного замера времени закройте тяжёлые программы на время прогона.
Опции: `--skip-loop` (не запускать медленный Python-вариант), `--loop-runs N`, `--runs N`, `--dims 2,4,6`.
