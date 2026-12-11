import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def max_residual(matrix: list[list[float]], solution: list[float], rhs: list[float]) -> float:
    return max(
        abs(sum(matrix[i][j] * solution[j] for j in range(len(solution))) - rhs[i])
        for i in range(len(solution))
    )


def jacobi_iteration(
    matrix: list[list[float]], rhs: list[float], tolerance: float, max_iterations: int
) -> tuple[list[float], int, list[float]]:
    
    size = len(matrix)
    current = [0.0] * size
    errors = []

    for iteration in range(1, max_iterations + 1):
        following = [
            (rhs[i] - sum(matrix[i][j] * current[j] for j in range(size) if j != i))
            / matrix[i][i]
            for i in range(size)
        ]
        error = max(abs(following[i] - current[i]) for i in range(size))
        errors.append(error)
        if error <= tolerance:
            return following, iteration, errors
        current = following
    raise RuntimeError("Метод Якоби не сошелся за заданное число итераций")


def gauss_seidel_iteration(
    matrix: list[list[float]], rhs: list[float], tolerance: float, max_iterations: int
) -> tuple[list[float], int, list[float]]:
    
    size = len(matrix)
    current = [0.0] * size
    errors = []
    for iteration in range(1, max_iterations + 1):
        previous = current[:]
        for i in range(size):
            current[i] = (rhs[i]
                - sum(matrix[i][j] * current[j] for j in range(i))
                - sum(matrix[i][j] * previous[j] for j in range(i + 1, size))
            ) / matrix[i][i]
        error = max(abs(current[i] - previous[i]) for i in range(size))
        errors.append(error)
        if error <= tolerance:
            return current, iteration, errors
    raise RuntimeError("Метод Зейделя не сошелся за заданное число итераций")


MATRIX = [
    [19.0, -4.0, -9.0, -1.0],
    [-2.0, 20.0, -2.0, -7.0],
    [6.0, -5.0, -25.0, 9.0],
    [-3.0, -2.0, -9.0, 12.0],
]
RIGHT_HAND_SIDE = [100.0, -5.0, 34.0, 69.0]
TOLERANCE = 1e-10
MAX_ITERATIONS = 10000


def print_convergence(errors: list[float]):
    selected = {1, 2, 3, 5, 10, 20, len(errors)}
    print("Изменение приближения по итерациям:")
    for iteration, error in enumerate(errors, start=1):
        if iteration in selected:
            print(f"  k={iteration:4d}: {error:.3e}")

def print_vector(label: str, values: list[float]):
    print(f"{label}: [" + ", ".join(f"{value:.8f}" for value in values) + "]")


def main():
    print(f"Точность: {TOLERANCE:g}")
    for name, method in (
        ("Простая итерация (Якоби)", jacobi_iteration),
        ("Метод Зейделя", gauss_seidel_iteration),
    ):
        solution, iterations, errors = method(
            MATRIX,
            RIGHT_HAND_SIDE,
            tolerance=TOLERANCE,
            max_iterations=MAX_ITERATIONS,
        )
        print(f"\n{name}")
        print_vector("Решение x", solution)
        print(f"Итераций: {iterations}")
        print(f"Последнее изменение x: {errors[-1]:.3e}")
        print(f"Невязка max|Ax-b|: {max_residual(MATRIX, solution, RIGHT_HAND_SIDE):.3e}")
        print_convergence(errors)


if __name__ == "__main__":
    main()
