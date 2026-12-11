import sys
from math import log, sqrt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def function(x: float) -> float:
    return 2.0**x - x * x - 0.5


def derivative(x: float) -> float:
    return log(2.0) * 2.0**x - 2.0 * x


def bisection_root(function, left: float, right: float, tolerance: float) -> tuple[float, int, list[float]]:
    f_left = function(left)
    f_right = function(right)
    if f_left == 0:
        return left, 0, []
    if f_right == 0:
        return right, 0, []
    if f_left * f_right > 0:
        raise ValueError("На концах интервала функция должна иметь разные знаки")
    
    errors = []
    iteration = 0
    while (right - left) / 2.0 > tolerance:
        iteration += 1
        middle = (left + right) / 2.0
        f_middle = function(middle)
        errors.append(abs(f_middle))
        if f_middle == 0:
            return middle, iteration, errors
        if f_left * f_middle < 0:
            right = middle
        else:
            left, f_left = middle, f_middle
    return (left + right) / 2.0, iteration, errors


def fixed_point_root(phi, initial: float, tolerance: float, max_iterations: int = 10000) -> tuple[float, int, list[float]]:
    current = initial
    errors = []
    for iteration in range(1, max_iterations + 1):
        following = phi(current)
        error = abs(following - current)
        errors.append(error)
        if error <= tolerance:
            return following, iteration, errors
        current = following
    raise RuntimeError("Метод простой итерации не сошелся")


def newton_root(function, derivative, initial: float, tolerance: float, max_iterations: int = 1000) -> tuple[float, int, list[float]]:
    current = initial
    errors = []
    for iteration in range(1, max_iterations + 1):
        slope = derivative(current)
        if abs(slope) <= 1e-15:
            raise ValueError("Производная равна нулю")
        following = current - function(current) / slope
        error = abs(following - current)
        errors.append(error)
        if error <= tolerance:
            return following, iteration, errors
        current = following
    raise RuntimeError("Метод Ньютона не сошелся")


def print_convergence(errors: list[float]):
    selected = {1, 2, 3, 5, 10, 20, 40, len(errors)}
    print("Изменение приближения по итерациям:")
    for iteration, error in enumerate(errors, start=1):
        if iteration in selected:
            print(f"  k={iteration:3d}: {error:.3e}")


def fixed_point_map(x: float) -> float:
    radicand = 2.0**x - 0.5
    if radicand < 0:
        raise ValueError("Fixed-point iteration left the real-valued domain")
    return sqrt(radicand)


def main():
    tolerance = 1e-10
    reference, _, _ = bisection_root(function, 1.0, 2.0, tolerance=1e-14)
    print("Положительный корень заключен на графике в интервале (1, 2).")
    print(f"Точность: {tolerance:g}; эталонный корень: {reference:.12f}")

    methods = (
        ("Простая итерация", lambda: fixed_point_root(fixed_point_map, 1.5, tolerance)),
        ("Метод Ньютона", lambda: newton_root(function, derivative, 2.0, tolerance)),
    )
    for name, run in methods:
        root, iterations, errors = run()
        print(f"\n{name}")
        print(f"Корень: {root:.12f}")
        print(f"|f(x)|: {abs(function(root)):.3e}")
        print(f"Итераций: {iterations}")
        print(f"Погрешность относительно бисекции: {abs(root - reference):.3e}")
        print(f"Последнее изменение приближения: {errors[-1]:.3e}")
        print_convergence(errors)


if __name__ == "__main__":
    main()
