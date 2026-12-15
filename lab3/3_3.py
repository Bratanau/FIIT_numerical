import sys
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


NODES = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
VALUES = [-0.5, 0.0, 0.5, 0.86603, 1.0, 0.86603]


def solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]: #Слау методом Гаусса Жордана
    size = len(matrix)
    augmented = [matrix[i][:] + [rhs[i]] for i in range(size)]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) <= 1e-15:
            raise ValueError("Нормальная система вырождена")
        
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]
        for j in range(column, size + 1):
            augmented[column][j] /= pivot
        for row in range(size):
            if row == column:
                continue

            factor = augmented[row][column]
            for j in range(column, size + 1):
                augmented[row][j] -= factor * augmented[column][j]
    return [augmented[i][-1] for i in range(size)]


def least_squares_polynomial(nodes: list[float], values: list[float], degree: int) -> tuple[list[float], float]: #Нормальная МНК
    if len(nodes) != len(values) or degree < 0 or degree >= len(nodes):
        raise ValueError("Некорректная степень полинома или размеры таблицы")
    
    matrix = [
        [sum(x ** (row + col) for x in nodes) for col in range(degree + 1)]
        for row in range(degree + 1)
    ]
    rhs = [
        sum(y * x**row for x, y in zip(nodes, values))
        for row in range(degree + 1)
    ]
    coefficients = solve_linear(matrix, rhs)
    error = sum(
        (polynomial_value(coefficients, x) - y) ** 2
        for x, y in zip(nodes, values)
    )
    return coefficients, error


def polynomial_value(coefficients: list[float], x: float) -> float: #схема горнера
    result = 0.0
    for coefficient in reversed(coefficients):
        result = result * x + coefficient
    return result


def main():
    approximations = []
    for degree in (1, 2):
        coefficients, squared_error = least_squares_polynomial(NODES, VALUES, degree)
        approximations.append(coefficients)
        print(f"\nПолином степени {degree}")
        print("Коэффициенты (от свободного члена):", coefficients)
        print(f"Сумма квадратов ошибок: {squared_error:.12g}")

    samples = [
        NODES[0] + (NODES[-1] - NODES[0]) * index / 300
        for index in range(301)
    ]
    for degree, coefficients in zip((1, 2), approximations):
        plt.plot(
            samples,
            [polynomial_value(coefficients, x) for x in samples],
            label=f"Полином степени {degree}",
        )
    plt.scatter(NODES, VALUES, color="black", zorder=3, label="Табличные точки")
    plt.title("Аппроксимация методом наименьших квадратов")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
