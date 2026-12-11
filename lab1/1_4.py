import sys
from math import copysign, sqrt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def jacobi_eigenvalues(
    matrix: list[list[float]], tolerance: float, max_iterations: int = 10000
) -> tuple[list[float], list[list[float]], int]:
    
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        raise ValueError("Матрица должна быть квадратной и непустой")
    
    a = [row[:] for row in matrix]
    if any(abs(a[i][j] - a[j][i]) > 1e-12 for i in range(size) for j in range(size)):
        raise ValueError("Метод вращений Якоби требует симметричную матрицу")
    
    vectors = [[float(i == j) for j in range(size)] for i in range(size)]
    for iteration in range(max_iterations + 1):
        p, q = max(
            ((i, j) for i in range(size) for j in range(i + 1, size)),
            key=lambda pair: abs(a[pair[0]][pair[1]]),
            default=(0, 0),
        )

        if size == 1 or abs(a[p][q]) <= tolerance:
            return [a[i][i] for i in range(size)], vectors, iteration
        
        tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
        tangent = copysign(1.0, tau) / (abs(tau) + sqrt(1.0 + tau * tau))
        cosine = 1.0 / sqrt(1.0 + tangent * tangent)
        sine = tangent * cosine
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - tangent * apq
        a[q][q] = aqq + tangent * apq
        a[p][q] = a[q][p] = 0.0
        for k in range(size):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = cosine * akp - sine * akq
                a[k][q] = a[q][k] = sine * akp + cosine * akq

            vkp, vkq = vectors[k][p], vectors[k][q]
            vectors[k][p] = cosine * vkp - sine * vkq
            vectors[k][q] = sine * vkp + cosine * vkq
    raise RuntimeError("Метод вращений Якоби не сошелся")


def print_vector(label: str, values: list[float]):
    print(f"{label}: [" + ", ".join(f"{value:.8f}" for value in values) + "]")


MATRIX = [
    [-7.0, 4.0, 5.0],
    [4.0, -6.0, -9.0],
    [5.0, -9.0, -8.0],
]
TOLERANCE = 1e-10


def main():
    eigenvalues, eigenvectors, iterations = jacobi_eigenvalues(
        MATRIX, tolerance=TOLERANCE
    )
    print(f"Итераций: {iterations}; точность: {TOLERANCE:g}")
    print_vector("Собственные значения", eigenvalues)
    print("Собственные векторы (столбцы матрицы V):")
    for row in eigenvectors:
        print("  [" + ", ".join(f"{value:.8f}" for value in row) + "]")
    for column, eigenvalue in enumerate(eigenvalues):
        vector = [eigenvectors[row][column] for row in range(len(MATRIX))]
        residual = max(
            abs(
                sum(MATRIX[row][col] * vector[col] for col in range(len(MATRIX)))
                - eigenvalue * vector[row]
            )
            for row in range(len(MATRIX))
        )
        print(f"Невязка для lambda[{column + 1}]: {residual:.3e}")


if __name__ == "__main__":
    main()
