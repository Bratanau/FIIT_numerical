"""Lab 4.2, variant 1: shooting and finite differences for a BVP."""

import sys
from math import exp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LEFT = 1.0
RIGHT = 2.0
COARSE_STEPS = 10
FINE_STEPS = 20
LEFT_BOUNDARY = (0.0, 1.0, 0.0)
RIGHT_BOUNDARY = (1.5, 1.0, exp(2.0))


def runge_romberg(coarse: float, fine: float, refinement: float, order: int):
    divisor = refinement**order - 1.0
    return fine + (fine - coarse) / divisor, abs(fine - coarse) / divisor


def solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(matrix)
    augmented = [matrix[i][:] + [rhs[i]] for i in range(size)]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) <= 1e-15:
            raise ValueError("Разностная система вырождена")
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


def rk4_step(function, x: float, y: float, velocity: float, step: float):
    def derivative(state_x: float, state_y: float, state_v: float):
        return state_v, function(state_x, state_y, state_v)

    k1y, k1v = derivative(x, y, velocity)
    k2y, k2v = derivative(
        x + step / 2, y + step * k1y / 2, velocity + step * k1v / 2
    )
    k3y, k3v = derivative(
        x + step / 2, y + step * k2y / 2, velocity + step * k2v / 2
    )
    k4y, k4v = derivative(x + step, y + step * k3y, velocity + step * k3v)
    return (
        y + step * (k1y + 2 * k2y + 2 * k3y + k4y) / 6,
        velocity + step * (k1v + 2 * k2v + 2 * k3v + k4v) / 6,
    )


def integrate_ivp(function, left, right, initial_y, initial_derivative, steps):
    step = (right - left) / steps
    points = [(left, initial_y, initial_derivative)]
    for i in range(steps):
        x, y, velocity = points[-1]
        next_y, next_velocity = rk4_step(function, x, y, velocity, step)
        points.append((left + (i + 1) * step, next_y, next_velocity))
    return points


def shooting_method(function, left, right, left_boundary, right_boundary, initial_parameter, steps):
    alpha_left, beta_left, value_left = left_boundary
    alpha_right, beta_right, value_right = right_boundary
    if abs(alpha_left) > 1e-15:
        def initial_conditions(parameter):
            derivative = parameter
            value = (value_left - beta_left * derivative) / alpha_left
            return value, derivative
    elif abs(beta_left) > 1e-15:
        def initial_conditions(parameter):
            return parameter, value_left / beta_left
    else:
        raise ValueError("Левое граничное условие вырождено")

    def solve(parameter):
        initial_y, initial_derivative = initial_conditions(parameter)
        return integrate_ivp(
            function, left, right, initial_y, initial_derivative, steps
        )

    def boundary_residual(points):
        _, y, derivative = points[-1]
        return alpha_right * y + beta_right * derivative - value_right

    first_parameter = initial_parameter
    first_points = solve(first_parameter)
    first_residual = boundary_residual(first_points)
    second_parameter = first_parameter + (1e-3 if first_parameter == 0 else abs(first_parameter) * 1e-3)
    second_points = solve(second_parameter)
    second_residual = boundary_residual(second_points)
    for _ in range(100):
        denominator = second_residual - first_residual
        if abs(denominator) <= 1e-15:
            raise ValueError("Секущие метода стрельбы имеют одинаковые невязки")
        parameter = second_parameter - second_residual * (
            second_parameter - first_parameter
        ) / denominator
        points = solve(parameter)
        residual = boundary_residual(points)
        if abs(residual) <= 1e-10:
            return points
        first_parameter, first_residual = second_parameter, second_residual
        second_parameter, second_residual = parameter, residual
    raise RuntimeError("Метод стрельбы не сошелся")


def finite_difference_bvp(
    coefficient_y2, coefficient_y1, coefficient_y, right_hand_side,
    left, right, left_boundary, right_boundary, steps
):
    if steps < 2:
        raise ValueError("Для разностной схемы нужно не менее двух шагов")
    step = (right - left) / steps
    size = steps + 1
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    alpha, beta, boundary_value = left_boundary
    matrix[0][0] = alpha - 3 * beta / (2 * step)
    matrix[0][1] = 2 * beta / step
    matrix[0][2] = -beta / (2 * step)
    rhs[0] = boundary_value
    for i in range(1, steps):
        x = left + i * step
        a = coefficient_y2(x)
        b = coefficient_y1(x)
        c = coefficient_y(x)
        matrix[i][i - 1] = a / step**2 - b / (2 * step)
        matrix[i][i] = -2 * a / step**2 + c
        matrix[i][i + 1] = a / step**2 + b / (2 * step)
        rhs[i] = right_hand_side(x)
    alpha, beta, boundary_value = right_boundary
    matrix[steps][steps - 2] = beta / (2 * step)
    matrix[steps][steps - 1] = -2 * beta / step
    matrix[steps][steps] = alpha + 3 * beta / (2 * step)
    rhs[steps] = boundary_value
    values = solve_linear(matrix, rhs)
    return [(left + i * step, values[i]) for i in range(size)]


def second_derivative(x: float, y: float, derivative: float) -> float:
    return y - 2.0 * derivative / x


def exact_solution(x: float) -> float:
    return exp(x) / x


def solve_shooting(steps: int) -> list[tuple[float, float, float]]:
    return shooting_method(
        second_derivative,
        LEFT,
        RIGHT,
        LEFT_BOUNDARY,
        RIGHT_BOUNDARY,
        1.0,
        steps,
    )


def solve_finite_difference(steps: int) -> list[tuple[float, float]]:
    return finite_difference_bvp(
        lambda x: x,
        lambda x: 2.0,
        lambda x: -x,
        lambda x: 0.0,
        LEFT,
        RIGHT,
        LEFT_BOUNDARY,
        RIGHT_BOUNDARY,
        steps,
    )


def main() -> None:
    shooting_coarse = solve_shooting(COARSE_STEPS)
    shooting_fine = solve_shooting(FINE_STEPS)
    difference_coarse = solve_finite_difference(COARSE_STEPS)
    difference_fine = solve_finite_difference(FINE_STEPS)

    shooting_rr = [
        runge_romberg(
            shooting_coarse[i][1], shooting_fine[2 * i][1], 2.0, 4
        )[1]
        for i in range(COARSE_STEPS + 1)
    ]
    difference_rr = [
        runge_romberg(
            difference_coarse[i][1], difference_fine[2 * i][1], 2.0, 2
        )[1]
        for i in range(COARSE_STEPS + 1)
    ]
    shooting_exact_error = max(
        abs(y - exact_solution(x)) for x, y, _ in shooting_fine
    )
    difference_exact_error = max(
        abs(y - exact_solution(x)) for x, y in difference_fine
    )

    print("Лабораторная 4.2 — краевая задача, вариант 1")
    print("x*y'' + 2*y' - x*y = 0, y'(1)=0, 1.5*y(2)+y'(2)=e^2")
    print("Точное решение: y=e^x/x")
    print(f"Шаги: h1={1 / COARSE_STEPS:g}, h2={1 / FINE_STEPS:g}")
    print(
        f"Стрельба: max-оценка Рунге–Ромберга (p=4) = {max(shooting_rr):.3e}; "
        f"макс. ошибка = {shooting_exact_error:.3e}"
    )
    print(
        f"Конечные разности: max-оценка Рунге–Ромберга (p=2) = "
        f"{max(difference_rr):.3e}; макс. ошибка = {difference_exact_error:.3e}"
    )
    print("\n x       Стрельба       Конечные разности       Точное решение")
    for index in (0, FINE_STEPS // 2, FINE_STEPS):
        x, shooting_y, _ = shooting_fine[index]
        _, difference_y = difference_fine[index]
        print(
            f"{x:4.2f}  {shooting_y:14.9f}  {difference_y:20.9f}  "
            f"{exact_solution(x):14.9f}"
        )


if __name__ == "__main__":
    main()
