# Java реализация

Требования: JDK 11+ (проверено на JDK 21). Внешних библиотек нет.

## Сборка

``` bash
cd java
javac -d out TestFunction.java Ais.java Bench.java
```

## Запуск

``` bash
# проверка корректности функций по контрольным значениям
java -cp out Bench --golden ../tests/golden/golden.csv

# 30 стартов на функцию; --warmup прогревает JIT перед измерением времени
java -cp out Bench --funcs rosenbrock,rastrigin --dims 2,10 --runs 30 --warmup 3 --out ../results/runs_java.csv
```

Опции: `--funcs` (имена через запятую или `all`), `--dims`, `--runs`, `--n_c`, `--alpha`, `--br`,
`--shifted 0|1`, `--seed_base`, `--warmup`, `--out`.
