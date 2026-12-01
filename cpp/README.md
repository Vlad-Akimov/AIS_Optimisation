# C++ реализация

Требования: компилятор с C++17 (g++ ≥ 9, clang, MSVC 2019+). Внешних библиотек нет.

## Сборка

``` bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Без CMake (g++ / MinGW):

``` bash
g++ -O2 -std=c++17 -o ais_bench main.cpp
```

## Запуск

``` bash
# проверка корректности функций по контрольным значениям
ais_bench --golden ../tests/golden/golden.csv

# 30 стартов на функцию, результат - CSV по одной строке на старт
ais_bench --funcs rosenbrock,rastrigin --dims 2,10 --runs 30 --out ../results/runs_cpp.csv
```

Опции: `--funcs` (имена через запятую или `all`), `--dims`, `--runs`, `--n_c`, `--alpha`, `--br`,
`--shifted 0|1`, `--seed_base`, `--warmup`, `--out`.
