import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def thomas_algorithm(
    lower: list[float], diagonal: list[float], upper: list[float], rhs: list[float]
) -> list[float]:
    size = len(diagonal)
    if size == 0 or any(len(vector) != size for vector in (lower, upper, rhs)):
        raise ValueError("Размеры диагоналей и правой части должны совпадать")
    
    c_prime = [0.0] * size
    d_prime = [0.0] * size

    if abs(diagonal[0]) <= 1e-15:
        raise ValueError("Нулевой ведущий элемент метода прогонки")
    
    c_prime[0] = upper[0] / diagonal[0]
    d_prime[0] = rhs[0] / diagonal[0]

    for i in range(1, size):
        pivot = diagonal[i] - lower[i] * c_prime[i - 1]

        if abs(pivot) <= 1e-15:
            raise ValueError("Нулевой ведущий элемент метода прогонки")
        
        c_prime[i] = upper[i] / pivot if i < size - 1 else 0.0
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / pivot
        
    result = [0.0] * size
    result[-1] = d_prime[-1]
    for i in range(size - 2, -1, -1):
        result[i] = d_prime[i] - c_prime[i] * result[i + 1]
    return result


def tridiagonal_residual(
    lower: list[float], diagonal: list[float], upper: list[float],
    solution: list[float], rhs: list[float]
) -> float:
    
    errors = []
    for i, value in enumerate(solution):
        total = diagonal[i] * value
        if i > 0:
            total += lower[i] * solution[i - 1]
        if i + 1 < len(solution):
            total += upper[i] * solution[i + 1]
        errors.append(abs(total - rhs[i]))
    return max(errors)


def print_vector(label: str, values: list[float]):
    print(f"{label}: [" + ", ".join(f"{value:.8f}" for value in values) + "]")


LOWER = [0.0, 5.0, -8.0, 6.0, 3.0]
DIAGONAL = [-11.0, -15.0, 11.0, -15.0, 6.0]
UPPER = [-9.0, -2.0, -3.0, 4.0, 0.0]
RIGHT_HAND_SIDE = [-122.0, -48.0, -14.0, -50.0, 42.0]


def main():
    solution = thomas_algorithm(LOWER, DIAGONAL, UPPER, RIGHT_HAND_SIDE)
    print_vector("Решение x", solution)
    print(
        f"Невязка max|Ax-b|: "
        f"{tridiagonal_residual(LOWER, DIAGONAL, UPPER, solution, RIGHT_HAND_SIDE):.3e}"
    )


if __name__ == "__main__":
    main()