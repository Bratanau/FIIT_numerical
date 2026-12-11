"""Lab 3.1, variant 1: Lagrange and Newton interpolation of sin(x)."""

import sys
from math import pi, sin

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TARGET = pi / 4.0
NODE_SETS = {
    "а": [0.1 * pi, 0.2 * pi, 0.3 * pi, 0.4 * pi],
    "б": [0.1 * pi, pi / 6.0, 0.3 * pi, 0.4 * pi],
}


def lagrange_value(nodes: list[float], values: list[float], x: float) -> float:
    result = 0.0
    for i, node in enumerate(nodes):
        basis = 1.0
        for j, other in enumerate(nodes):
            if i != j:
                basis *= (x - other) / (node - other)
        result += values[i] * basis
    return result


def newton_divided_differences(nodes: list[float], values: list[float]) -> list[float]:
    coefficients = values[:]
    for order in range(1, len(nodes)):
        for i in range(len(nodes) - 1, order - 1, -1):
            coefficients[i] = (
                coefficients[i] - coefficients[i - 1]
            ) / (nodes[i] - nodes[i - order])
    return coefficients


def newton_interpolation(nodes: list[float], coefficients: list[float], x: float) -> float:
    result = coefficients[-1]
    for i in range(len(nodes) - 2, -1, -1):
        result = coefficients[i] + (x - nodes[i]) * result
    return result


def main() -> None:
    true_value = sin(TARGET)
    print("Лабораторная 3.1 — интерполяция y = sin(x), вариант 1")
    print(f"x* = pi/4 = {TARGET:.12f}; sin(x*) = {true_value:.12f}")
    for label, nodes in NODE_SETS.items():
        values = [sin(node) for node in nodes]
        coefficients = newton_divided_differences(nodes, values)
        lagrange_result = lagrange_value(nodes, values, TARGET)
        newton_result = newton_interpolation(nodes, coefficients, TARGET)
        print(f"\nНабор узлов {label}:")
        print("Узлы:", ", ".join(f"{node:.8f}" for node in nodes))
        print("Коэффициенты Ньютона:", ", ".join(f"{c:.10g}" for c in coefficients))
        print(f"P_L(x*) = {lagrange_result:.12f}")
        print(f"P_N(x*) = {newton_result:.12f}")
        print(f"|sin(x*) - P_L(x*)| = {abs(true_value - lagrange_result):.3e}")
        print(f"|sin(x*) - P_N(x*)| = {abs(true_value - newton_result):.3e}")


if __name__ == "__main__":
    main()
