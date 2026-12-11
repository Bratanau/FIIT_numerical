import sys
from math import sqrt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARAMETER = 2.0
TOLERANCE = 1e-10


def system(point: list[float]) -> list[float]:
    x1, x2 = point
    a = PARAMETER
    return [
        (x1 * x1 + a * a) * x2 - a**3,
        (x1 - a / 2.0) ** 2 + (x2 - a / 2.0) ** 2 - a * a,
    ]


def fixed_point_map(point: list[float]) -> list[float]:
    x1, x2 = point
    a = PARAMETER
    radicand = a * a - (x2 - a / 2.0) ** 2

    if radicand < 0:
        raise ValueError("Выход за пределы области вещ значений")
    next_x1 = a / 2.0 + sqrt(radicand)
    next_x2 = a**3 / (x1 * x1 + a * a)
    return [next_x1, next_x2]


def fixed_point_system(phi, initial: list[float], tolerance: float, max_iterations: int = 10000) -> tuple[list[float], int, list[float]]:
    current = initial[:]
    errors = []

    for iteration in range(1, max_iterations + 1):
        following = phi(current)
        error = max(abs(following[i] - current[i]) for i in range(len(current)))
        errors.append(error)
        if error <= tolerance:
            return following, iteration, errors
        current = following
    raise RuntimeError("Метод простой итерации для системы не сошелся")


def solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(matrix)
    augmented = [matrix[i][:] + [rhs[i]] for i in range(size)]

    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) <= 1e-15:
            raise ValueError("Якобиан вырожден")
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]

        for j in range(column, size + 1):
            augmented[column][j] /= pivot
        for row in range(size):
            if row != column:
                factor = augmented[row][column]
                for j in range(column, size + 1):
                    augmented[row][j] -= factor * augmented[column][j]

    return [augmented[i][-1] for i in range(size)]


def numerical_jacobian(function, point: list[float]) -> list[list[float]]:
    base = function(point)
    size = len(point)
    jacobian = [[0.0] * size for _ in range(size)]

    for column in range(size):
        step = 1e-6 * max(1.0, abs(point[column]))
        shifted = point[:]
        shifted[column] += step
        values = function(shifted)
        for row in range(size):
            jacobian[row][column] = (values[row] - base[row]) / step

    return jacobian


def newton_system(function, initial: list[float], tolerance: float, max_iterations: int = 1000) -> tuple[list[float], int, list[float]]:
    current = initial[:]
    errors = []

    for iteration in range(1, max_iterations + 1):
        residual = function(current)
        if max(abs(value) for value in residual) <= tolerance:
            return current, iteration - 1, errors
        
        jacobian = numerical_jacobian(function, current)
        correction = solve_linear(jacobian, [-value for value in residual])
        current = [current[i] + correction[i] for i in range(len(current))]
        error = max(abs(value) for value in correction)
        errors.append(error)

        if error <= tolerance and max(abs(value) for value in function(current)) <= tolerance:
            return current, iteration, errors
    raise RuntimeError("Метод Ньютона для системы не сошелся")


def print_convergence(errors: list[float]):
    selected = {1, 2, 3, 5, 10, 15, len(errors)}
    print("Изменение приближения по итерациям:")
    for iteration, error in enumerate(errors, start=1):
        if iteration in selected:
            print(f"  k={iteration:3d}: {error:.3e}")


def main():
    initial = [2.0, 1.0]
    print(f"a = {PARAMETER:g}; начальное приближение: {initial}; точность: {TOLERANCE:g}")
    for name, method in (
        ("Метод простой итерации", fixed_point_system),
        ("Метод Ньютона", newton_system),
    ):
        iteration_tolerance = TOLERANCE / 10.0 if method is fixed_point_system else TOLERANCE
        solution, iterations, errors = method(
            fixed_point_map if method is fixed_point_system else system,
            initial,
            tolerance=iteration_tolerance,
        )
        residual = system(solution)
        print(f"\n{name}")
        print(f"x1 = {solution[0]:.12f}; x2 = {solution[1]:.12f}")
        print(f"Итераций: {iterations}")
        print(f"Невязка: max|F(x)| = {max(abs(value) for value in residual):.3e}")
        if errors:
            print(f"Последнее изменение приближения: {errors[-1]:.3e}")
            print_convergence(errors)


if __name__ == "__main__":
    main()
