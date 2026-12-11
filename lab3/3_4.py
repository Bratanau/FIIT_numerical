"""Lab 3.4, variant 1: derivatives from all tabulated data."""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


NODES = [-1.0, 0.0, 1.0, 2.0, 3.0]
VALUES = [-0.5, 0.0, 0.5, 0.86603, 1.0]
TARGET = 1.0


def tabulated_derivatives(
    nodes: list[float], values: list[float], x: float
) -> tuple[float, float]:
    if len(nodes) != len(values) or len(nodes) < 3:
        raise ValueError("Нужно не менее трех табличных точек")
    if any(nodes[i + 1] <= nodes[i] for i in range(len(nodes) - 1)):
        raise ValueError("Узлы должны строго возрастать")
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError("Точка дифференцирования вне таблицы")
    first = second = 0.0
    for i, node in enumerate(nodes):
        factors = [nodes[j] for j in range(len(nodes)) if j != i]
        denominator = 1.0
        for other in factors:
            denominator *= node - other
        first_basis = 0.0
        for omitted in range(len(factors)):
            product = 1.0
            for j, factor in enumerate(factors):
                if j != omitted:
                    product *= x - factor
            first_basis += product
        second_basis = 0.0
        for first_omitted in range(len(factors)):
            for second_omitted in range(len(factors)):
                if first_omitted == second_omitted:
                    continue
                product = 1.0
                for j, factor in enumerate(factors):
                    if j not in (first_omitted, second_omitted):
                        product *= x - factor
                second_basis += product
        first += values[i] * first_basis / denominator
        second += values[i] * second_basis / denominator
    return first, second


def main() -> None:
    first, second = tabulated_derivatives(NODES, VALUES, TARGET)
    print("Лабораторная 3.4 — производные табличной функции, вариант 1")
    print(f"В точке x = {TARGET:g}:")
    print(f"f'(x)  = {first:.12f}")
    print(f"f''(x) = {second:.12f}")


if __name__ == "__main__":
    main()
