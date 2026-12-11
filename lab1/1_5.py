import sys
from math import sqrt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def qr_decomposition(
    matrix: list[list[float | complex]]
) -> tuple[list[list[complex]], list[list[complex]]]:
    
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        raise ValueError("Матрица должна быть квадратной и непустой")
    
    columns = [[complex(matrix[row][col]) for row in range(size)] for col in range(size)]
    q_columns: list[list[complex]] = []
    r = [[0j] * size for _ in range(size)]
    for j in range(size):
        vector = columns[j][:]
        for i, q_column in enumerate(q_columns):
            coefficient = sum(q_column[k].conjugate() * vector[k] for k in range(size))
            r[i][j] = coefficient
            vector = [vector[k] - coefficient * q_column[k] for k in range(size)]
        norm = sqrt(sum(abs(value) ** 2 for value in vector))
        if norm <= 1e-15:
            for candidate in range(size):
                vector = [complex(row == candidate) for row in range(size)]
                for q_column in q_columns:
                    coefficient = sum(
                        q_column[k].conjugate() * vector[k] for k in range(size)
                    )
                    vector = [
                        vector[k] - coefficient * q_column[k] for k in range(size)
                    ]
                norm = sqrt(sum(abs(value) ** 2 for value in vector))
                if norm > 1e-15:
                    break
            else:
                raise ValueError("Не удалось построить ортонормированный базис QR")
            q_columns.append([value / norm for value in vector])
            r[j][j] = 0j
            continue
        r[j][j] = complex(norm)
        q_columns.append([value / norm for value in vector])
    q = [[q_columns[col][row] for col in range(size)] for row in range(size)]
    return q, r


def eigenvalues_2x2(block: list[list[complex]]) -> tuple[complex, complex]:
    trace = block[0][0] + block[1][1]
    determinant = block[0][0] * block[1][1] - block[0][1] * block[1][0]
    discriminant = (trace * trace - 4.0 * determinant) ** 0.5
    return (trace + discriminant) / 2.0, (trace - discriminant) / 2.0


def qr_eigenvalues(
    matrix: list[list[float | complex]], tolerance: float, max_iterations: int = 10000
) -> tuple[list[complex], int]:
    size = len(matrix)
    a = [[complex(value) for value in row] for row in matrix]
    if size == 0 or any(len(row) != size for row in matrix):
        raise ValueError("Матрица должна быть квадратной и непустой")
    for iteration in range(max_iterations + 1):
        lower_norm = max(
            (abs(a[i][j]) for i in range(size) for j in range(i)), default=0.0
        )
        if lower_norm <= tolerance:
            return [a[i][i] for i in range(size)], iteration
        shift = a[-1][-1]
        if size >= 2:
            roots = eigenvalues_2x2(
                [[a[-2][-2], a[-2][-1]], [a[-1][-2], a[-1][-1]]]
            )
            shift = min(roots, key=lambda value: abs(value - a[-1][-1]))
        shifted = [
            [a[i][j] - (shift if i == j else 0j) for j in range(size)]
            for i in range(size)
        ]
        q, r = qr_decomposition(shifted)
        a = [
            [
                sum(r[i][k] * q[k][j] for k in range(size))
                + (shift if i == j else 0j)
                for j in range(size)
            ]
            for i in range(size)
        ]
    raise RuntimeError("QR-алгоритм не сошелся")


MATRIX = [
    [3.0, -7.0, -1.0],
    [-9.0, -8.0, 7.0],
    [5.0, 2.0, 2.0],
]
TOLERANCE = 1e-10


def print_complex_matrix(label: str, matrix: list[list[complex]]) -> None:
    print(label)
    for row in matrix:
        print("  [" + ", ".join(f"{value.real:.6f}{value.imag:+.6f}j" for value in row) + "]")


def main():
    q, r = qr_decomposition(MATRIX)
    eigenvalues, iterations = qr_eigenvalues(MATRIX, tolerance=TOLERANCE)
    print("Лабораторная 1.5 — QR-разложение и QR-алгоритм")
    print_complex_matrix("Матрица Q:", q)
    print_complex_matrix("Матрица R:", r)
    print(f"Итераций QR-алгоритма: {iterations}; точность: {TOLERANCE:g}")
    for index, value in enumerate(eigenvalues, start=1):
        print(f"lambda[{index}] = {value.real:.10f}{value.imag:+.10f}j")


if __name__ == "__main__":
    main()
