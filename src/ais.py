"""
Упрощённая искусственная иммунная сеть (п. 4.1.4 книги Карпенко) с опциональным
сжатием сети по порогу br (шаги 2.4 и 3 полной модели п. 4.1.2).
Реализация для задачи МИНИМИЗАЦИИ. Спецификация: spec/ALGORITHM.md.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from functions import TestFunction


@dataclass
class AISConfig:
    """Параметры алгоритма (стр. 202 книги)."""
    population_size: int = 50       # |S^b|
    n_best: int = 10                # n_b - лучших для клонирования
    n_clones: int = 100             # n_c - клонов на одно антитело
    n_keep_after_mutation: int = 5  # n_d - лучших клонов после мутации
    alpha: float = 0.04             # коэффициент мутации
    br: float = 0.0                 # порог сжатия сети (0 - сжатие выключено)
    stagnation_limit: int = 20      # delta_t
    max_iterations: int = 10_000    # страховка от бесконечного цикла
    seed: int | None = None

    def __post_init__(self) -> None:
        """Валидация параметров - чтобы ошибки ловились сразу."""
        if self.population_size <= 0:
            raise ValueError("population_size must be > 0")
        if not (0 < self.n_best <= self.population_size):
            raise ValueError("n_best must be in (0, population_size]")
        if self.n_clones <= 0:
            raise ValueError("n_clones must be > 0")
        if not (0 < self.n_keep_after_mutation <= self.n_best * self.n_clones):
            raise ValueError(
                "n_keep_after_mutation must be in (0, n_best * n_clones]"
            )
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")
        if self.br < 0:
            raise ValueError("br must be >= 0")
        if self.stagnation_limit <= 0:
            raise ValueError("stagnation_limit must be > 0")


@dataclass
class AISResult:
    """Результат одного запуска."""
    x_best: np.ndarray
    f_best: float
    n_iterations: int       # число выполненных итераций (включая δt итераций стагнации)
    t_end: int              # итерация последнего улучшения (начало стагнации, как в книге)
    n_evaluations: int      # n_f - число вычислений функции
    history: list[float] = field(default_factory=list)
    final_population: np.ndarray | None = None
    final_fitness: np.ndarray | None = None


class ImmuneNetworkOptimizer:
    """
    Упрощённая иммунная сеть (4.1.4).

    Отличия от полной модели 4.1.2:
      - только BG-аффинность (= фитнес);
      - нет клеток памяти и коэффициента обновления;
      - BB-аффинность используется только для сжатия по br (если br > 0).
    """

    def __init__(self, test_func: "TestFunction", config: AISConfig) -> None:
        self.test_func = test_func
        self.dim = test_func.dim
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.n_evaluations = 0
        self.history: list[float] = []

    # ---------- служебные ----------

    def _evaluate_population(self, S: np.ndarray) -> np.ndarray:
        """Пакетное вычисление фитнеса (учитывает счётчик испытаний)."""
        self.n_evaluations += len(S)
        return self.test_func.evaluate_batch(S)

    # ---------- шаги алгоритма ----------

    def _initialize(self) -> np.ndarray:
        """Шаг 1: случайная инициализация |S^b| антител."""
        return self.test_func.random_population(
            size=self.cfg.population_size, rng=self.rng
        )

    def _clone(self, S_best: np.ndarray) -> np.ndarray:
        """Шаг 2: клонирование n_b лучших по n_c копий."""
        return np.repeat(S_best, self.cfg.n_clones, axis=0)

    def _mutate(self, S_clones: np.ndarray) -> np.ndarray:
        """Шаг 3: мутация X += alpha * U(-0.5, 0.5), обрезка по границам."""
        noise = self.rng.uniform(-0.5, 0.5, size=S_clones.shape)
        return self.test_func.clip(S_clones + self.cfg.alpha * noise)

    @staticmethod
    def _compress(
        S: np.ndarray, fitness: np.ndarray, n_keep: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Оставить n_keep лучших (наименьший fitness), устойчивая сортировка."""
        idx = np.argsort(fitness, kind="stable")[:n_keep]
        return S[idx], fitness[idx]

    def _suppression_mask(self, S_sorted: np.ndarray) -> np.ndarray:
        """
        Сжатие сети по br. S_sorted отсортирована по возрастанию f.
        Жадно: если антитело i осталось, удаляем все худшие антитела на расстоянии <= br.
        """
        n = len(S_sorted)
        D = np.linalg.norm(S_sorted[:, None, :] - S_sorted[None, :, :], axis=2)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if keep[i]:
                keep[i + 1:] &= D[i, i + 1:] > self.cfg.br
        return keep

    def _next_population(
        self, S: np.ndarray, fitness: np.ndarray,
        S_m: np.ndarray, fit_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Шаг 5: объединение S^b ∪ S^m, (опционально) сжатие по br, усечение до |S^b|."""
        size = self.cfg.population_size
        S_all = np.vstack([S, S_m])
        fit_all = np.concatenate([fitness, fit_m])

        if self.cfg.br <= 0:
            return self._compress(S_all, fit_all, size)

        S_all, fit_all = self._compress(S_all, fit_all, len(S_all))
        keep = self._suppression_mask(S_all)
        S_all, fit_all = S_all[keep][:size], fit_all[keep][:size]

        deficit = size - len(S_all)
        if deficit > 0:  # дополняем случайными антителами
            S_new = self.test_func.random_population(size=deficit, rng=self.rng)
            fit_new = self._evaluate_population(S_new)
            S_all, fit_all = self._compress(
                np.vstack([S_all, S_new]),
                np.concatenate([fit_all, fit_new]), size,
            )
        return S_all, fit_all

    # ---------- главный цикл ----------

    def optimize(self) -> AISResult:
        S = self._initialize()
        fitness = self._evaluate_population(S)
        f_best = float(np.min(fitness))
        self.history.append(f_best)
        stagnation = 0
        n_iter = 0
        t_last = 0

        for t in range(1, self.cfg.max_iterations + 1):
            n_iter = t
            S_best, _ = self._compress(S, fitness, self.cfg.n_best)      # 1
            S_clones = self._clone(S_best)                               # 2
            S_mut = self._mutate(S_clones)                               # 3
            fit_mut = self._evaluate_population(S_mut)                   # 4
            S_m, fit_m = self._compress(
                S_mut, fit_mut, self.cfg.n_keep_after_mutation
            )
            S, fitness = self._next_population(S, fitness, S_m, fit_m)   # 5

            new_best = float(fitness[0])
            if new_best < f_best - 1e-12:
                f_best = new_best
                stagnation = 0
                t_last = t
            else:
                stagnation += 1
            self.history.append(f_best)

            if stagnation >= self.cfg.stagnation_limit:                  # 6
                break

        return AISResult(
            x_best=S[0].copy(),
            f_best=float(fitness[0]),
            n_iterations=n_iter,
            t_end=t_last,
            n_evaluations=self.n_evaluations,
            history=self.history,
            final_population=S.copy(),
            final_fitness=fitness.copy(),
        )
