"""
Тестовые функции (Приложение Б книги Карпенко + стандартные расширения).
Все функции - для МИНИМИЗАЦИИ. Подробная спецификация: spec/functions.md.

Каждая функция вычисляется пакетно: evaluate_batch(X) для X формы (n, dim)
возвращает вектор формы (n,). Вызов f(x) для одной точки - обёртка над ним.
"""
from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Tuple, Union


# Метаданные

@dataclass
class FunctionInfo:
    """Метаданные тестовой функции."""
    name: str
    dim: int
    bounds: Union[Tuple[float, float], List[Tuple[float, float]]]
    f_star: float
    x_star: List[np.ndarray]          # ВСЕ известные точки минимума (с учётом сдвига)
    description: str = ""
    x_metric_valid: bool = True       # False, если расстояние до оптимума не имеет смысла


def default_shift(dim: int, hi: float) -> np.ndarray:
    """Детерминированный сдвиг x0_i = 0.4*hi*sin(i+1), i = 0..dim-1 (одинаков во всех языках)."""
    return 0.4 * hi * np.sin(np.arange(dim) + 1.0)


# Базовый класс

class TestFunction(ABC):
    """Абстрактный базовый класс для тестовых функций."""

    __test__ = False  # чтобы pytest не принимал класс за тест

    NAME: ClassVar[str] = ""
    BOUNDS: ClassVar[Tuple[float, float]] = (-1.0, 1.0)
    MIN_DIM: ClassVar[int] = 1
    FIXED_DIM: ClassVar[Optional[int]] = None
    SUPPORTS_SHIFT: ClassVar[bool] = True
    X_METRIC_VALID: ClassVar[bool] = True
    DESCRIPTION: ClassVar[str] = ""

    def __init__(self, dim: int, shift: Optional[np.ndarray] = None):
        self.dim = dim
        self._validate_dim()

        if shift is not None and not self.SUPPORTS_SHIFT:
            raise ValueError(f"{self.NAME}: сдвиг не поддерживается")
        self.shift = (np.zeros(dim) if shift is None
                      else np.asarray(shift, dtype=float).ravel())
        if self.shift.size != dim:
            raise ValueError("Размер сдвига не совпадает с dim")

        self.info = self._build_info()
        if shift is not None:
            self.info.x_star = [x + self.shift for x in self.info.x_star]

    # ---------- что нужно определить в наследниках ----------

    @abstractmethod
    def _f_batch(self, Z: np.ndarray) -> np.ndarray:
        """f для сдвинутых координат Z формы (n, dim) -> (n,)."""

    @abstractmethod
    def _z_star(self) -> List[np.ndarray]:
        """Точки минимума в сдвинутых координатах."""

    # ---------- общий интерфейс ----------

    def _build_info(self) -> FunctionInfo:
        return FunctionInfo(
            name=self.NAME,
            dim=self.dim,
            bounds=self.BOUNDS,
            f_star=0.0,
            x_star=self._z_star(),
            description=self.DESCRIPTION,
            x_metric_valid=self.X_METRIC_VALID,
        )

    def _validate_dim(self) -> None:
        if self.FIXED_DIM is not None and self.dim != self.FIXED_DIM:
            raise ValueError(
                f"{self.NAME} определена только для dim={self.FIXED_DIM}, "
                f"получено dim={self.dim}"
            )
        if self.dim < self.MIN_DIM:
            raise ValueError(
                f"{self.NAME} требует dim >= {self.MIN_DIM}, получено dim={self.dim}"
            )

    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        """Пакетное вычисление: X формы (n, dim) -> (n,)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.dim:
            raise ValueError(f"{self.NAME}: ожидалось dim={self.dim}, получено {X.shape[1]}")
        return self._f_batch(X - self.shift)

    def __call__(self, X: np.ndarray) -> float:
        X = np.asarray(X, dtype=float).ravel()
        if X.size != self.dim:
            raise ValueError(f"{self.NAME}: ожидалось dim={self.dim}, получено {X.size}")
        return float(self.evaluate_batch(X[None, :])[0])

    # ---------- вспомогательные методы ----------

    def _get_bounds_array(self) -> np.ndarray:
        """Границы в виде массива shape (dim, 2)."""
        b = self.info.bounds
        if isinstance(b, tuple):
            return np.tile(np.array(b, dtype=float), (self.dim, 1))
        return np.array(b, dtype=float)

    def is_feasible(self, X: np.ndarray) -> bool:
        bounds = self._get_bounds_array()
        return bool(np.all((X >= bounds[:, 0]) & (X <= bounds[:, 1])))

    def clip(self, X: np.ndarray) -> np.ndarray:
        bounds = self._get_bounds_array()
        return np.clip(X, bounds[:, 0], bounds[:, 1])

    def random_point(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        bounds = self._get_bounds_array()
        return rng.uniform(bounds[:, 0], bounds[:, 1], size=self.dim)

    def random_population(self, size: int,
                          rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Случайная популяция shape (size, dim)."""
        if rng is None:
            rng = np.random.default_rng()
        bounds = self._get_bounds_array()
        low = np.tile(bounds[:, 0], (size, 1))
        high = np.tile(bounds[:, 1], (size, 1))
        return rng.uniform(low, high)

    def distances_to_optima(self, X: np.ndarray) -> np.ndarray:
        """Евклидовы расстояния от точки X до каждого известного оптимума."""
        X = np.asarray(X, dtype=float).ravel()
        return np.array([np.linalg.norm(X - x_opt) for x_opt in self.info.x_star])

    def distance_to_nearest_optimum(self, X: np.ndarray) -> float:
        """Евклидово расстояние до ближайшего известного оптимума."""
        return float(self.distances_to_optima(X).min())


# Конкретные функции

class SphereFunction(TestFunction):
    """f = Σ z_i²"""
    NAME = "Sphere"
    BOUNDS = (-5.12, 5.12)
    DESCRIPTION = "Унимодальная гладкая функция - базовый тест"

    def _f_batch(self, Z):
        return np.sum(Z ** 2, axis=1)

    def _z_star(self):
        return [np.zeros(self.dim)]


class RosenbrockFunction(TestFunction):
    """f = Σ [100 (z_{i+1} - z_i²)² + (1 - z_i)²]. Овражная функция."""
    NAME = "Rosenbrock"
    BOUNDS = (-2.048, 2.048)
    MIN_DIM = 2
    DESCRIPTION = "Овражная функция, классический тест для популяционных алгоритмов"

    def _f_batch(self, Z):
        return np.sum(100.0 * (Z[:, 1:] - Z[:, :-1] ** 2) ** 2
                      + (1.0 - Z[:, :-1]) ** 2, axis=1)

    def _z_star(self):
        return [np.ones(self.dim)]


class RastriginFunction(TestFunction):
    """f = Σ [z_i² - 10 cos(2π z_i) + 10]. Сильно мультимодальная."""
    NAME = "Rastrigin"
    BOUNDS = (-5.12, 5.12)
    DESCRIPTION = "Сильно мультимодальная функция с регулярной сеткой локальных минимумов"

    def _f_batch(self, Z):
        return np.sum(Z ** 2 - 10.0 * np.cos(2.0 * np.pi * Z) + 10.0, axis=1)

    def _z_star(self):
        return [np.zeros(self.dim)]


class AckleyFunction(TestFunction):
    """f = -20 exp(-0.2 sqrt(mean z²)) - exp(mean cos 2πz) + 20 + e."""
    NAME = "Ackley"
    BOUNDS = (-5.12, 5.12)
    DESCRIPTION = "Мультимодальная функция с узкой воронкой вокруг глобального минимума"

    def _f_batch(self, Z):
        n = Z.shape[1]
        t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(Z ** 2, axis=1) / n))
        t2 = -np.exp(np.sum(np.cos(2.0 * np.pi * Z), axis=1) / n)
        return t1 + t2 + 20.0 + np.e

    def _z_star(self):
        return [np.zeros(self.dim)]


class GriewankFunction(TestFunction):
    """f = Σ z²/4000 - Π cos(z_i/√i) + 1."""
    NAME = "Griewank"
    BOUNDS = (-10.0, 10.0)
    DESCRIPTION = "Мультимодальная функция со слабой связью между координатами"

    def _f_batch(self, Z):
        i = np.arange(1, self.dim + 1, dtype=float)
        return (np.sum(Z ** 2, axis=1) / 4000.0
                - np.prod(np.cos(Z / np.sqrt(i)), axis=1) + 1.0)

    def _z_star(self):
        return [np.zeros(self.dim)]


class LevyFunction(TestFunction):
    """Стандартная функция Леви; w_i = 1 + (z_i - 1)/4, оптимум в z = (1, ..., 1)."""
    NAME = "Levy"
    BOUNDS = (-10.0, 10.0)
    DESCRIPTION = "Мультимодальная функция с очень большим числом локальных минимумов"

    def _f_batch(self, Z):
        W = 1.0 + (Z - 1.0) / 4.0
        t1 = np.sin(np.pi * W[:, 0]) ** 2
        mid = np.sum((W[:, :-1] - 1.0) ** 2
                     * (1.0 + 10.0 * np.sin(np.pi * W[:, :-1] + 1.0) ** 2), axis=1)
        last = (W[:, -1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * W[:, -1]) ** 2)
        return t1 + mid + last

    def _z_star(self):
        return [np.ones(self.dim)]


class SchwefelFunction(TestFunction):
    """Форма из книги: f = max_i |z_i|. Негладкая унимодальная."""
    NAME = "Schwefel"
    BOUNDS = (-5.12, 5.12)
    DESCRIPTION = "Негладкая унимодальная функция (max-норма), форма из Приложения Б"

    def _f_batch(self, Z):
        return np.max(np.abs(Z), axis=1)

    def _z_star(self):
        return [np.zeros(self.dim)]


class StepFunction(TestFunction):
    """f = Σ (floor(z_i) + 6): кусочно-постоянная, минимум на плато z_i ∈ [-5.12; -5)."""
    NAME = "Step"
    BOUNDS = (-5.12, 5.12)
    SUPPORTS_SHIFT = False
    X_METRIC_VALID = False
    DESCRIPTION = "Кусочно-постоянная функция (плато без градиента); оптимум - целая область"

    def _f_batch(self, Z):
        return np.sum(np.floor(Z) + 6.0, axis=1)

    def _z_star(self):
        # представитель плато; метрика по x для этой функции отключена
        return [np.full(self.dim, -5.06)]


class HimmelblauFunction(TestFunction):
    """f = (x1² + x2 - 11)² + (x1 + x2² - 7)². Четыре глобальных минимума."""
    NAME = "Himmelblau"
    BOUNDS = (-6.0, 6.0)
    FIXED_DIM = 2
    SUPPORTS_SHIFT = False
    DESCRIPTION = "4 одинаковых глобальных минимума - проверяет способность находить несколько решений"

    OPTIMA = [
        np.array([3.0, 2.0]),
        np.array([-2.805118, 3.131312]),
        np.array([3.584428, -1.848126]),
        np.array([-3.779310, -3.283186]),
    ]

    def _f_batch(self, Z):
        x1, x2 = Z[:, 0], Z[:, 1]
        return (x1 ** 2 + x2 - 11.0) ** 2 + (x1 + x2 ** 2 - 7.0) ** 2

    def _z_star(self):
        return [x.copy() for x in self.OPTIMA]


# Реестр

FUNCTION_REGISTRY = {
    "sphere":     SphereFunction,
    "rosenbrock": RosenbrockFunction,
    "rastrigin":  RastriginFunction,
    "ackley":     AckleyFunction,
    "griewank":   GriewankFunction,
    "levy":       LevyFunction,
    "schwefel":   SchwefelFunction,
    "step":       StepFunction,
    "himmelblau": HimmelblauFunction,
}


def get_function(name: str, dim: int = 2, shifted: bool = False) -> TestFunction:
    """Фабрика: экземпляр тестовой функции по имени. shifted=True - детерминированный сдвиг оптимума."""
    name_lower = name.lower()
    if name_lower not in FUNCTION_REGISTRY:
        available = ", ".join(FUNCTION_REGISTRY.keys())
        raise KeyError(f"Неизвестная функция: '{name}'. Доступные: {available}")
    cls = FUNCTION_REGISTRY[name_lower]
    shift = default_shift(dim, cls.BOUNDS[1]) if shifted else None
    return cls(dim=dim, shift=shift)


def list_functions() -> List[str]:
    return list(FUNCTION_REGISTRY.keys())
