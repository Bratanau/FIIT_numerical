import sys
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


NODES = [0.0, 1.0, 2.0, 3.0, 4.0]
VALUES = [0.0, 0.5, 0.86603, 1.0, 0.86603]
TARGET = 1.5


def thomas_algorithm(lower: list[float], diagonal: list[float], upper: list[float], rhs: list[float]) -> list[float]:
    size = len(diagonal)
    c_prime = [0.0] * size
    d_prime = [0.0] * size
    c_prime[0] = upper[0] / diagonal[0]
    d_prime[0] = rhs[0] / diagonal[0]
    for i in range(1, size):
        pivot = diagonal[i] - lower[i] * c_prime[i - 1]
        if abs(pivot) <= 1e-15:
            raise ValueError("Нулевой ведущий элемент метода прогонки")
        c_prime[i] = upper[i] / pivot if i + 1 < size else 0.0
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / pivot
    result = [0.0] * size
    result[-1] = d_prime[-1]
    for i in range(size - 2, -1, -1):
        result[i] = d_prime[i] - c_prime[i] * result[i + 1]
    return result


def natural_cubic_spline_value(nodes: list[float], values: list[float], x: float) -> float:
    size = len(nodes)
    if size < 2 or len(values) != size:
        raise ValueError("Требуются как минимум два узла")
    if any(nodes[i + 1] <= nodes[i] for i in range(size - 1)):
        raise ValueError("Узлы должны строго возрастать")
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError("Точка вычисления вне интервала узлов")
    widths = [nodes[i + 1] - nodes[i] for i in range(size - 1)]
    second = [0.0] * size
    if size > 2:
        count = size - 2
        lower = [0.0] * count
        diagonal = [0.0] * count
        upper = [0.0] * count
        rhs = [0.0] * count
        for i in range(1, size - 1):
            row = i - 1
            lower[row] = widths[i - 1] if row > 0 else 0.0
            diagonal[row] = 2.0 * (widths[i - 1] + widths[i])
            upper[row] = widths[i] if row + 1 < count else 0.0
            rhs[row] = 6.0 * (
                (values[i + 1] - values[i]) / widths[i]
                - (values[i] - values[i - 1]) / widths[i - 1]
            )
        second[1:-1] = thomas_algorithm(lower, diagonal, upper, rhs)
    interval = min(
        next((i for i in range(size - 1) if nodes[i] <= x <= nodes[i + 1]), size - 2),
        size - 2,)
    h = widths[interval]
    left_weight = (nodes[interval + 1] - x) / h
    right_weight = (x - nodes[interval]) / h
    return (
        second[interval] * left_weight**3 * h * h / 6.0
        + second[interval + 1] * right_weight**3 * h * h / 6.0
        + (values[interval] - second[interval] * h * h / 6.0) * left_weight
        + (values[interval + 1] - second[interval + 1] * h * h / 6.0) * right_weight
    )


def plot_spline():
    samples = [
        NODES[0] + (NODES[-1] - NODES[0]) * index / 300
        for index in range(301)
    ]
    plt.plot(
        samples,
        [natural_cubic_spline_value(NODES, VALUES, x) for x in samples],
        label="Естественный кубический сплайн",
    )
    plt.scatter(NODES, VALUES, color="red", zorder=3, label="Табличные точки")
    plt.scatter([TARGET], [natural_cubic_spline_value(NODES, VALUES, TARGET)],
                color="black", zorder=4, label=f"S({TARGET:g})")
    plt.title("Интерполяция естественным кубическим сплайном")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    value = natural_cubic_spline_value(NODES, VALUES, TARGET)
    print(f"S({TARGET:g}) = {value:.12f}")
    plot_spline()


if __name__ == "__main__":
    main()
