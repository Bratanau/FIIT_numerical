import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def lu_decomposition(matrix: list[list[float]]) -> tuple[list[list[float]], list[list[float]], list[int], int]:
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        raise ValueError("Матрица должна быть квадратной и непустой")
    
    upper = [row[:] for row in matrix]
    lower = [[0.0] * size for _ in range(size)]
    permutation = list(range(size))
    sign = 1
    
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(upper[row][column]))
        if abs(upper[pivot_row][column]) <= 1e-15:
            raise ValueError("Матрица вырождена")
        
        if pivot_row != column:
            upper[column], upper[pivot_row] = upper[pivot_row], upper[column]
            permutation[column], permutation[pivot_row] = permutation[pivot_row], permutation[column]
            lower[column][:column], lower[pivot_row][:column] = lower[pivot_row][:column], lower[column][:column]
            sign *= -1
        lower[column][column] = 1.0
        for row in range(column + 1, size):
            factor = upper[row][column] / upper[column][column]
            lower[row][column] = factor
            for col in range(column, size):
                upper[row][col] -= factor * upper[column][col]
    return lower, upper, permutation, sign


def solve_from_lu(
    lower: list[list[float]], upper: list[list[float]], permutation: list[int], rhs: list[float]
) -> list[float]:
    size = len(lower)
    if len(rhs) != size:
        raise ValueError("Размер вектора правой части не совпадает с матрицей")
    intermediate = [0.0] * size
    for i in range(size):
        intermediate[i] = rhs[permutation[i]] - sum(
            lower[i][j] * intermediate[j] for j in range(i)
        )
    result = [0.0] * size
    for i in range(size - 1, -1, -1):
        result[i] = (
            intermediate[i] - sum(upper[i][j] * result[j] for j in range(i + 1, size))
        ) / upper[i][i]
    return result


def solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    lower, upper, permutation, _ = lu_decomposition(matrix)
    return solve_from_lu(lower, upper, permutation, rhs)


def determinant(matrix: list[list[float]]) -> float:
    _, upper, _, sign = lu_decomposition(matrix)
    result = float(sign)
    for i in range(len(upper)):
        result *= upper[i][i]
    return result


def inverse_matrix(matrix: list[list[float]]) -> list[list[float]]:
    size = len(matrix)
    lower, upper, permutation, _ = lu_decomposition(matrix)
    columns = [
        solve_from_lu(lower, upper, permutation, [float(i == j) for i in range(size)])
        for j in range(size)
    ]
    return [[columns[j][i] for j in range(size)] for i in range(size)]


def max_residual(matrix: list[list[float]], solution: list[float], rhs: list[float]) -> float:
    return max(
        abs(sum(matrix[i][j] * solution[j] for j in range(len(solution))) - rhs[i])
        for i in range(len(solution))
    )


def print_vector(label: str, values: list[float]):
    print(f"{label}: [" + ", ".join(f"{value:.8f}" for value in values) + "]")


def print_matrix(label: str, matrix: list[list[float]]):
    print(f"{label}:")
    for row in matrix:
        print("  [" + ", ".join(f"{value:.6f}" for value in row) + "]")


MATRIX = [
    [1.0, 2.0, -2.0, 6.0],
    [-3.0, -5.0, 14.0, 13.0],
    [1.0, 2.0, -2.0, -2.0],
    [-2.0, -4.0, 5.0, 10.0],
]
RIGHT_HAND_SIDE = [24.0, 41.0, 0.0, 20.0]


def main():
    solution = solve_linear(MATRIX, RIGHT_HAND_SIDE)
    print_vector("Решение", solution)
    print(f"Определитель: {determinant(MATRIX):.10g}")
    print_matrix("Обратная матрица", inverse_matrix(MATRIX))
    print(f"Невязка max|Ax-b|: {max_residual(MATRIX, solution, RIGHT_HAND_SIDE):.3e}")


if __name__ == "__main__":
    main()