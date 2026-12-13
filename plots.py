"""Графики решений и погрешностей варианта 12"""

import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "euler": ("Неявный Эйлер", "#136e96", "o"),
    "trapezoid": ("Трапеции", "#bc5114", "s"),
    "radau": ("Радау IIA", "#10724c", "^"),
}


def plot_solution(output, problem, exact, x, solutions):
    fig = plt.figure(figsize=(10, 7.3))
    grid = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.26)
    for j in range(2):
        ax = fig.add_subplot(grid[0, j])
        # В начале линейной задачи видны колебания второй компоненты
        zoom = problem == "linear" and j == 1
        right = 0.08 if zoom else 1
        fine = np.linspace(0, right, 1001)
        ax.plot(fine, exact(fine)[:, j], color="#222222", label="Точное решение")
        for i, (method, (y, _)) in enumerate(solutions.items()):
            label, color, marker = STYLES[method]
            # Разносим маркеры по узлам, сохраняя исходные значения
            ax.plot(
                x,
                y[:, j],
                color=color,
                label=label,
                marker=marker,
                fillstyle="none",
                markevery=1 if zoom else (2 * i + 1, 7),
                linestyle="--",
                linewidth=1.2,
            )
        ax.set(xlim=(0, right), xlabel="x", ylabel=f"$y_{j + 1}$", title=f"Компонента $y_{j + 1}(x)$")
        ax.grid(alpha=0.25)

    ax = fig.add_subplot(grid[1, :])
    for method, (_, E) in solutions.items():
        _, color, marker = STYLES[method]
        # При x = 0 ошибка равна нулю, логарифм в этой точке не определен
        ax.semilogy(x[1:], E[1:], color=color, marker=marker, markevery=8)
    ax.set(xlim=(0, 1), xlabel="x", ylabel="$E_k$", title="Большая из двух абсолютных ошибок в узле")
    ax.grid(alpha=0.25)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.savefig(output / f"{problem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(output, problem, grids, maxima):
    # Для линейной задачи берем только сетки с h ≤ 0,001
    start = 1 if problem == "linear" else 0
    N = grids[start:]
    fig, ax = plt.subplots(figsize=(9, 4))
    for method, values in maxima.items():
        label, color, marker = STYLES[method]
        ax.loglog(N, values[start:], color=color, marker=marker, label=label)
    ax.set_xticks(N, labels=N)
    ax.minorticks_off()
    ax.set(xlabel="Число шагов N", ylabel="$E_{max}$")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(output / f"{problem}_convergence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cost(output, problem, costs):
    # Одна точка соответствует одной сетке, обе оси логарифмические
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, values in costs.items():
        name, color, marker = STYLES[method]
        ms, errors = zip(*values)
        ax.loglog(ms, errors, color=color, marker=marker, label=name)
    ax.set(xlabel="Медиана времени решения, мс", ylabel="Максимальная ошибка по сетке")
    ax.grid(which="major", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / f"{problem}_cost.png", dpi=210)
    plt.close(fig)
