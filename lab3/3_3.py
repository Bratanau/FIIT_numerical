"""Lab 3.3, variant 1: least-squares lines, quadratics, and ASCII plot."""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


NODES = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
VALUES = [-0.5, 0.0, 0.5, 0.86603, 1.0, 0.86603]


def solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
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


def least_squares_polynomial(
    nodes: list[float], values: list[float], degree: int
) -> tuple[list[float], float]:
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


def polynomial_value(coefficients: list[float], x: float) -> float:
    result = 0.0
    for coefficient in reversed(coefficients):
        result = result * x + coefficient
    return result


def ascii_plot(rows: int = 17, columns: int = 65) -> str:
    line_coefficients, _ = least_squares_polynomial(NODES, VALUES, 1)
    quadratic_coefficients, _ = least_squares_polynomial(NODES, VALUES, 2)
    x_min, x_max = NODES[0], NODES[-1]
    samples = [
        x_min + (x_max - x_min) * index / (columns - 1)
        for index in range(columns)
    ]
    all_values = VALUES[:]
    for x in samples:
        all_values.append(polynomial_value(line_coefficients, x))
        all_values.append(polynomial_value(quadratic_coefficients, x))
    y_min, y_max = min(all_values), max(all_values)
    if y_max == y_min:
        y_max = y_min + 1.0
    grid = [[" "] * columns for _ in range(rows)]

    def row_for(value: float) -> int:
        return round((y_max - value) * (rows - 1) / (y_max - y_min))

    def draw(values: list[float], marker: str) -> None:
        for column, value in enumerate(values):
            row = row_for(value)
            grid[row][column] = marker if grid[row][column] == " " else "+"

    draw([polynomial_value(line_coefficients, x) for x in samples], "1")
    draw([polynomial_value(quadratic_coefficients, x) for x in samples], "2")
    for x, y in zip(NODES, VALUES):
        column = round((x - x_min) * (columns - 1) / (x_max - x_min))
        grid[row_for(y)][column] = "o"

    lines = []
    for index, row in enumerate(grid):
        y_value = y_max - index * (y_max - y_min) / (rows - 1)
        lines.append(f"{y_value:7.3f} |{''.join(row)}")
    lines.append("        +" + "-" * columns)
    lines.append(f"         {x_min:g}{' ' * (columns - 7)}{x_max:g}")
    lines.append("         o — исходные точки; 1 — полином степени 1; 2 — степени 2")
    return "\n".join(lines)


def main() -> None:
    print("Лабораторная 3.3 — МНК, вариант 1")
    approximations = []
    for degree in (1, 2):
        coefficients, squared_error = least_squares_polynomial(NODES, VALUES, degree)
        approximations.append(coefficients)
        print(f"\nПолином степени {degree}")
        print("Коэффициенты (от свободного члена):", coefficients)
        print(f"Сумма квадратов ошибок: {squared_error:.12g}")

    print("\nГрафик исходной функции и приближающих полиномов:")
    print(ascii_plot())


if __name__ == "__main__":
    main()
