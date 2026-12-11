"""Lab 3.5, variant 1: quadrature and Runge-Romberg error estimates."""

import sys
from math import log

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LEFT = -1.0
RIGHT = 1.0
COARSE_STEP = 0.5
FINE_STEP = 0.25


def left_rectangle_integral(function, left: float, right: float, steps: int) -> float:
    width = (right - left) / steps
    return width * sum(function(left + i * width) for i in range(steps))


def right_rectangle_integral(function, left: float, right: float, steps: int) -> float:
    width = (right - left) / steps
    return width * sum(function(left + (i + 1) * width) for i in range(steps))


def midpoint_integral(function, left: float, right: float, steps: int) -> float:
    width = (right - left) / steps
    return width * sum(function(left + (i + 0.5) * width) for i in range(steps))


def trapezoid_integral(function, left: float, right: float, steps: int) -> float:
    width = (right - left) / steps
    total = (function(left) + function(right)) / 2.0
    total += sum(function(left + i * width) for i in range(1, steps))
    return width * total


def simpson_integral(function, left: float, right: float, steps: int) -> float:
    if steps % 2:
        raise ValueError("Для метода Симпсона требуется четное число шагов")
    width = (right - left) / steps
    total = function(left) + function(right)
    total += 4.0 * sum(function(left + i * width) for i in range(1, steps, 2))
    total += 2.0 * sum(function(left + i * width) for i in range(2, steps, 2))
    return width * total / 3.0


def runge_romberg(coarse: float, fine: float, refinement: float, order: int):
    divisor = refinement**order - 1.0
    return fine + (fine - coarse) / divisor, abs(fine - coarse) / divisor


def integrand(x: float) -> float:
    return x / (2.0 * x + 5.0)


def exact_integral() -> float:
    def primitive(x: float) -> float:
        return x / 2.0 - 5.0 * log(2.0 * x + 5.0) / 4.0

    return primitive(RIGHT) - primitive(LEFT)


def main() -> None:
    coarse_steps = round((RIGHT - LEFT) / COARSE_STEP)
    fine_steps = round((RIGHT - LEFT) / FINE_STEP)
    methods = (
        ("Левые прямоугольники", left_rectangle_integral, 1),
        ("Правые прямоугольники", right_rectangle_integral, 1),
        ("Средние прямоугольники", midpoint_integral, 2),
        ("Трапеции", trapezoid_integral, 2),
        ("Симпсон", simpson_integral, 4),
    )
    exact = exact_integral()
    print("Лабораторная 3.5 — интегрирование y=x/(2x+5), вариант 1")
    print(f"Интервал [{LEFT:g}, {RIGHT:g}], h1={COARSE_STEP:g}, h2={FINE_STEP:g}")
    print(f"Точное значение интеграла: {exact:.12f}")
    for name, method, order in methods:
        coarse = method(integrand, LEFT, RIGHT, coarse_steps)
        fine = method(integrand, LEFT, RIGHT, fine_steps)
        corrected, estimate = runge_romberg(coarse, fine, 2.0, order)
        print(f"\n{name} (порядок {order})")
        print(f"I(h1) = {coarse:.12f}; I(h2) = {fine:.12f}")
        print(f"Оценка Рунге–Ромберга: {estimate:.3e}")
        print(f"Экстраполированное значение: {corrected:.12f}")
        print(f"Фактическая ошибка на h2: {abs(fine - exact):.3e}")


if __name__ == "__main__":
    main()
