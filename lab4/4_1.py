"""Lab 4.1, variant 1: Euler, RK4, and Adams methods for an IVP."""

import sys
from math import cos, sin

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LEFT = 0.0
RIGHT = 1.0
INITIAL_Y = 1.0
INITIAL_DERIVATIVE = 1.0
COARSE_STEPS = 10
FINE_STEPS = 20


def runge_romberg(coarse: float, fine: float, refinement: float, order: int):
    divisor = refinement**order - 1.0
    return fine + (fine - coarse) / divisor, abs(fine - coarse) / divisor


def rk4_step(function, x: float, y: float, velocity: float, step: float):
    def derivative(state_x: float, state_y: float, state_v: float):
        return state_v, function(state_x, state_y, state_v)

    k1y, k1v = derivative(x, y, velocity)
    k2y, k2v = derivative(
        x + step / 2.0, y + step * k1y / 2.0, velocity + step * k1v / 2.0
    )
    k3y, k3v = derivative(
        x + step / 2.0, y + step * k2y / 2.0, velocity + step * k2v / 2.0
    )
    k4y, k4v = derivative(x + step, y + step * k3y, velocity + step * k3v)
    next_y = y + step * (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
    next_velocity = velocity + step * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0
    return next_y, next_velocity


def solve_ivp_second_order(function, left, right, initial_y, initial_derivative, steps, method):
    if steps < 1:
        raise ValueError("Число шагов должно быть положительным")
    if method not in {"euler", "rk4", "adams"}:
        raise ValueError("Неизвестный метод интегрирования")
    step = (right - left) / steps
    points = [(left, initial_y, initial_derivative)]
    for i in range(steps):
        x, y, velocity = points[-1]
        if method == "euler":
            next_y = y + step * velocity
            next_velocity = velocity + step * function(x, y, velocity)
        elif method == "rk4" or i < 3:
            next_y, next_velocity = rk4_step(function, x, y, velocity, step)
        else:
            previous = []
            for offset in range(1, 5):
                px, py, pv = points[-offset]
                previous.append((pv, function(px, py, pv)))
            next_y = y + step * (
                55 * previous[0][0] - 59 * previous[1][0]
                + 37 * previous[2][0] - 9 * previous[3][0]
            ) / 24.0
            next_velocity = velocity + step * (
                55 * previous[0][1] - 59 * previous[1][1]
                + 37 * previous[2][1] - 9 * previous[3][1]
            ) / 24.0
        points.append((left + (i + 1) * step, next_y, next_velocity))
    return points


def second_derivative(x: float, y: float, derivative: float) -> float:
    return sin(3.0 * x) - y


def exact_solution(x: float) -> float:
    return cos(x) + 11.0 * sin(x) / 8.0 - sin(3.0 * x) / 8.0


def main() -> None:
    print("Лабораторная 4.1 — y'' + y = sin(3x), вариант 1")
    print("y(0)=1, y'(0)=1, x in [0,1], h=0.1")
    print("Метод       Итераций  Ошибка Рунге-Ромберга  Макс. ошибка точного решения")
    for method, order in (("euler", 1), ("rk4", 4), ("adams", 4)):
        coarse = solve_ivp_second_order(
            second_derivative,
            LEFT,
            RIGHT,
            INITIAL_Y,
            INITIAL_DERIVATIVE,
            COARSE_STEPS,
            method,
        )
        fine = solve_ivp_second_order(
            second_derivative,
            LEFT,
            RIGHT,
            INITIAL_Y,
            INITIAL_DERIVATIVE,
            FINE_STEPS,
            method,
        )
        estimates = [
            runge_romberg(coarse[i][1], fine[2 * i][1], 2.0, order)[1]
            for i in range(COARSE_STEPS + 1)
        ]
        exact_error = max(abs(point[1] - exact_solution(point[0])) for point in fine)
        print(
            f"{method:10s} {COARSE_STEPS:8d} {max(estimates):22.3e} {exact_error:29.3e}"
        )

    print("\nУзловые значения RK4 при h=0.1:")
    coarse_rk4 = solve_ivp_second_order(
        second_derivative,
        LEFT,
        RIGHT,
        INITIAL_Y,
        INITIAL_DERIVATIVE,
        COARSE_STEPS,
        "rk4",
    )
    for x, y, _ in coarse_rk4:
        print(f"x={x:.1f}: y_num={y:.10f}, y_exact={exact_solution(x):.10f}")


if __name__ == "__main__":
    main()
