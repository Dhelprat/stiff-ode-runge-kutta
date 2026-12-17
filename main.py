import math
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

METHODS = {
    "euler": ([[1.0]], [1.0]),
    "midpoint": ([[1 / 2]], [1.0]),
    "trapezoid": ([[0.0, 0.0], [1 / 2, 1 / 2]], [1 / 2, 1 / 2]),
    "radau": ([[5 / 12, -1 / 12], [3 / 4, 1 / 4]], [3 / 4, 1 / 4]),
    "gauss4": (
        [[1 / 4, 1 / 4 - math.sqrt(3) / 6], [1 / 4 + math.sqrt(3) / 6, 1 / 4]],
        [1 / 2, 1 / 2],
    ),
    "lobatto4": (
        [[0, 0, 0], [5 / 24, 1 / 3, -1 / 24], [1 / 6, 2 / 3, 1 / 6]],
        [1 / 6, 2 / 3, 1 / 6],
    ),
}


def linear(y):
    return np.array([-y[0], 999 * y[0] - 1000 * y[1]])


def linear_jacobian(_):
    return np.array([[-1, 0], [999, -1000]])


def linear_exact(x):
    return np.column_stack((np.exp(-x), np.exp(-x) - np.exp(-1000 * x)))


def kaps(y):
    return np.array([-1002 * y[0] + 1000 * y[1] ** 2, y[0] - y[1] - y[1] ** 2])


def kaps_jacobian(y):
    return np.array([[-1002, 2000 * y[1]], [1, -1 - 2 * y[1]]])


def kaps_exact(x):
    return np.column_stack((np.exp(-2 * x), np.exp(-x)))


def lup_solve(a, b):
    n = len(b)
    lu = a.copy()
    p = list(range(n))
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(lu[i, k]))
        if abs(lu[pivot, k]) < 1e-14:
            raise ArithmeticError("Нулевой ведущий элемент в системе Ньютона")
        if pivot != k:
            lu[[k, pivot]] = lu[[pivot, k]]
            p[k], p[pivot] = p[pivot], p[k]
        for i in range(k + 1, n):
            lu[i, k] /= lu[k, k]
            for j in range(k + 1, n):
                lu[i, j] -= lu[i, k] * lu[k, j]

    x = b[p]
    for i in range(n):
        x[i] -= sum(lu[i, j] * x[j] for j in range(i))
    for i in range(n - 1, -1, -1):
        x[i] -= sum(lu[i, j] * x[j] for j in range(i + 1, n))
        x[i] /= lu[i, i]
    return x


def rk_step(F, J, y, h, method, tol=1e-13, max_iter=10, *, show=False):
    b, c = METHODS[method]
    s, n = len(c), len(y)
    K = np.tile(h * F(y), (s, 1))
    for iteration in range(max_iter + 1):
        Y = np.tile(y, (s, 1))
        for i in range(s):
            for j in range(s):
                Y[i] += b[i][j] * K[j]
        R = np.array([K[i] - h * F(Y[i]) for i in range(s)])
        residual = np.max(np.abs(R))
        if show:
            print(f"{iteration:2}  {residual:.3e} " + "".join(f"{value:14.10f}" for value in K.ravel()))
        if residual <= tol:
            return y + sum(c[i] * K[i] for i in range(s)), iteration, residual
        if iteration == max_iter:
            raise RuntimeError(f"Метод Ньютона не сошелся, невязка {residual:.3e}")

        D = np.eye(s * n)
        for i in range(s):
            J_i = J(Y[i])
            for j in range(s):
                D[i * n : (i + 1) * n, j * n : (j + 1) * n] -= h * b[i][j] * J_i
        delta = lup_solve(D, -R.ravel())
        K += delta.reshape(s, n)


def solve(F, J, y0, N, method):
    h = 1.0 / N
    x = np.arange(N + 1) * h
    y = np.empty((N + 1, len(y0)))
    y[0] = y0
    total = 0
    worst_residual = 0.0
    for k in range(N):
        y[k + 1], corrections, residual = rk_step(F, J, y[k], h, method)
        total += corrections
        worst_residual = max(worst_residual, residual)
    return x, y, total, worst_residual


def stability(z, method):
    if method == "euler":
        return 1 / (1 - z)
    if method in ("midpoint", "trapezoid"):
        return (2 + z) / (2 - z)
    if method == "radau":
        return (6 + 2 * z) / (6 - 4 * z + z * z)
    if method in ("gauss4", "lobatto4"):
        return (12 + 6 * z + z * z) / (12 - 6 * z + z * z)


def check_first_step():
    print("Быстрая составляющая v = y₁ − y₂. Множитель за один шаг")
    print("     N       z      Точно  Явн. Эйлер     Эйлер   Ср. точка   Трапеции      Радау      Гаусс    Лобатто")
    for N in (100, 500, 1000, 10000):
        z = -1000 / N
        factors = "".join(f"{stability(z, m):11.6f}" for m in METHODS)
        print(f"{N:6}  {z:6g}  {math.exp(z):9.6f}  {1 + z:9g}{factors}")
    print("  → Отрицательный множитель меняет знак v. При модуле меньше единицы v затухает")
    print("  → При N = 100 явный Эйлер увеличил бы модуль v в 9 раз за шаг")

    h = 0.01
    print("\nЗадача Капса. Первый шаг Радау IIA при h = 0.01")
    print(" m    Невязка            K₁₁           K₁₂           K₂₁           K₂₂")
    y, corrections, residual = rk_step(kaps, kaps_jacobian, np.array([1.0, 1.0]), h, "radau", show=True)
    error = np.max(abs(y - kaps_exact(h)[0]))
    print(f"  → Поправок Ньютона — {corrections}, невязка стадий {residual:.2e}, ошибка в узле {error:.2e}")


def compare_accuracy(F, grids, solutions, maxima):
    print("\nСравнение по максимальной ошибке на всей сетке")
    for i in (0, -1):
        best = min(errors[i] for errors in maxima.values())
        names = [STYLES[m][0] for m in METHODS if f"{maxima[m][i]:.4e}" == f"{best:.4e}"]
        print(f"  → N = {grids[i]}, минимум E_max ≈ {best:.4e} — {', '.join(names)}")

    print(f"Схемы одного порядка при N = {grids[0]}")
    for first, second in [("midpoint", "trapezoid"), ("gauss4", "lobatto4")]:
        label = f"{STYLES[first][0]} и {STYLES[second][0]}"
        if F is linear:
            gap = np.max(abs(solutions[first][0] - solutions[second][0]))
            print(f"  → {label}. Максимальная разность решений {gap:.2e}")
        else:
            ratio = maxima[first][0] / maxima[second][0]
            print(f"  → {label}. Отношение E_max первого ко второму {ratio:.2f}")

    if F is linear:
        y, E = solutions["trapezoid"]
        h = 1 / grids[0]
        print(f"  → Трапеции при x = {h:g} дали y₂ = {y[1, 1]:.6f}, точное значение {linear_exact(h)[0, 1]:.6f}")
        print(f"    Максимум ошибки в {max(E) / E[-1]:.0f} раз больше, чем в конце отрезка")
        euler = maxima["euler"]
        print(f"  → У Эйлера при N = {grids[0]} и {grids[1]} ошибки {euler[0]:.5f} и {euler[1]:.5f}")
        print(f"    Узел x = {1/grids[1]:g} с быстрым изменением решения есть только на второй из этих сеток")
    else:
        errors = maxima["lobatto4"]
        print(f"  → У Лобатто при N = {grids[2]} и {grids[3]} оценка p = {math.log2(errors[2] / errors[3]):.3f}")
        print(f"    На последней сетке E_max = {errors[-1]:.2e}. На таком уровне на p влияет округление")

    print(f"При удвоении числа шагов с {grids[-2]} до {grids[-1]}")
    for method, values in maxima.items():
        ratio = values[-2] / values[-1]
        print(f"  → {STYLES[method][0]:17} E_max(N) / E_max(2N) = {ratio:5.2f}, p = {math.log2(ratio):6.3f}")


def measure_time(F, J, y0, grids):
    print("\nВремя решения в мс. Медиана пяти запусков после прогрева")
    print("     N     Эйлер  Ср. точка  Трапеции     Радау     Гаусс   Лобатто    Минимум")
    times = {method: [] for method in METHODS}
    ranges = {}
    for N in grids:
        samples = {method: [] for method in METHODS}
        methods = list(METHODS)
        for repeat in range(6):
            for method in methods:
                start = perf_counter()
                solve(F, J, y0, N, method)
                elapsed = 1000 * (perf_counter() - start)
                if repeat:
                    samples[method].append(elapsed)
            methods = methods[1:] + methods[:1]
        for method, runs in samples.items():
            times[method].append(median(runs))
            ranges[method, N] = min(runs), max(runs)
        fastest = min(times, key=lambda m: times[m][-1])
        print(f"{N:6}" + "".join(f"{times[m][-1]:10.2f}" for m in METHODS) + f"    {STYLES[fastest][0]}")
    return times, ranges


def compare_targets(grids, targets, maxima, times, ranges):
    for target in targets:
        print(f"\nДопуск E_max ≤ {target:g}. Лучшее время каждого метода на проверенных сетках")
        qualified = []
        for method, errors in maxima.items():
            suitable = [(ms, N, E) for ms, N, E in zip(times[method], grids, errors) if E <= target]
            label = STYLES[method][0]
            if not suitable:
                print(f"  {label:17} допуск не достигнут, минимум E_max = {min(errors):.3e}")
                continue
            ms, N, E = min(suitable)
            print(f"  {label:17} N = {N:5}, E_max = {E:.3e}, {ms:.2f} мс")
            qualified.append((ms, method, N))
        if len(qualified) >= 2:
            (ms, first, n), (other_ms, second, m) = sorted(qualified)[:2]
            print(f"  → Лучшее время по медиане — {STYLES[first][0]}, N = {n}, {ms:.2f} мс")
            if ranges[first, n][1] >= ranges[second, m][0]:
                print(f"    Диапазоны двух лучших методов пересекаются. Разница медиан {other_ms - ms:.2f} мс")
            else:
                print(f"    {STYLES[second][0]} при N = {m} — в {other_ms / ms:.2f} раза дольше")


def study(output, F, J, exact, y0, grids, targets, title):
    print(f"\n{title}, y(0) = {y0}, h = 1/N")
    print("Метод                  N       E_max       x_max      E_end       p    Поправок   Макс. невязка")
    maxima = {method: [] for method in METHODS}
    corrections = {method: [] for method in METHODS}
    solutions = {}
    difference = 0.0
    for method in METHODS:
        for i, N in enumerate(grids):
            x, y, total, residual = solve(F, J, y0, N, method)
            E = np.max(np.abs(y - exact(x)), axis=1)
            k = np.argmax(E)
            order = "    —"
            if i > 0 and N == 2 * grids[i - 1]:
                order = f"{math.log2(maxima[method][-1] / E[k]):.3f}"
            maxima[method].append(E[k])
            corrections[method].append(total)
            print(f"{STYLES[method][0]:17} {N:5}   {E[k]:.5e}   {x[k]:.5f}   {E[-1]:.5e}"
                  f"   {order}   {total:6}      {residual:.2e}")
            if F is linear:
                slow = stability(-1 / N, method) ** np.arange(N + 1)
                fast = stability(-1000 / N, method) ** np.arange(N + 1)
                control = np.column_stack((slow, slow - fast))
                difference = max(difference, np.max(abs(y - control)))
            if i == 0:
                x_main = x
                solutions[method] = y, E

    if F is linear:
        print(f"  → Наибольшее расхождение с расчётом через R(z) — {difference:.2e}")
    j = 1 if F is linear else 0
    print(f"\nКомпонента y{j + 1} при N = {grids[0]}")
    print("     x      Точно      Эйлер  Ср. точка   Трапеции      Радау      Гаусс    Лобатто")
    for k in (1, 2, 4, grids[0] // 2, grids[0]):
        values = "".join(f"{solutions[m][0][k, j]:11.8f}" for m in METHODS)
        print(f"{x_main[k]:6.2f}{exact(x_main[k])[0, j]:11.8f}{values}")

    compare_accuracy(F, grids, solutions, maxima)
    plot_solution(output, F.__name__, exact, x_main, solutions)
    plot_convergence(output, F.__name__, grids, maxima)
    times, ranges = measure_time(F, J, y0, grids)
    for method, counts in corrections.items():
        for i, (n, m) in enumerate(zip(grids, grids[1:])):
            if counts[i] == counts[i + 1]:
                ratio = times[method][i + 1] / times[method][i]
                print(f"  → {STYLES[method][0]} при N = {n} и {m} — по {counts[i]} поправок, "
                      f"отношение времён {ratio:.2f}")
    compare_targets(grids, targets, maxima, times, ranges)
    plot_cost(output, F.__name__, times, maxima)


def main():
    output = Path(__file__).with_name("results")
    output.mkdir(exist_ok=True)
    check_first_step()
    study(output, linear, linear_jacobian, linear_exact, [1, 0],
          [100, 1000, 2000, 4000, 8000, 16000], [0.02, 0.001, 1e-5], "Линейная система")
    study(output, kaps, kaps_jacobian, kaps_exact, [1, 1],
          [100, 200, 400, 800, 1600, 3200], [1e-4, 1e-7, 1e-9], "Задача Капса")


# построение графиков
plt.rcParams.update({"font.size": 11, "legend.fontsize": 10.5})
STYLES = {
    "euler": ("Неявный Эйлер", "#175e9c", "o"),
    "midpoint": ("Средняя точка", "#784ab2", "D"),
    "trapezoid": ("Трапеции", "#ce5a09", "s"),
    "radau": ("Радау IIA", "#14804b", "^"),
    "gauss4": ("Гаусс — Лежандр", "#bf3158", "v"),
    "lobatto4": ("Лобатто IIIA", "#007f92", "P"),
}


def draw_curve(ax, method, x, y, markevery=1):
    label, color, marker = STYLES[method]
    paired = method in ("trapezoid", "lobatto4")
    ax.plot(x, y, label=label, color=color, marker=marker, markevery=markevery,
            linestyle="--" if paired else "-", linewidth=1.6,
            markersize=4 if paired else 7, fillstyle="full" if paired else "none")


def plot_solution(output, problem, exact, x, solutions):
    fig = plt.figure(figsize=(10, 7.5))
    grid = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.23, top=0.825)
    for j in range(2):
        ax = fig.add_subplot(grid[0, j])
        zoom = problem == "linear" and j == 1
        right = 0.08 if zoom else 1
        fine = np.linspace(0, right, 1001)
        for i, (method, (y, _)) in enumerate(solutions.items()):
            draw_curve(ax, method, x, y[:, j], 1 if zoom else (2 * i + 1, 13))
        ax.plot(fine, exact(fine)[:, j], color="#222222", label="Точное решение",
                linestyle=":", linewidth=2.2)
        ax.set(xlim=(0, right), xlabel="x", ylabel=f"$y_{j + 1}$", title=f"Компонента $y_{j + 1}(x)$")
        ax.grid(alpha=0.23)

    ax = fig.add_subplot(grid[1, :])
    for i, (method, (_, E)) in enumerate(solutions.items()):
        draw_curve(ax, method, x[1:], E[1:], (2 * i, 13))
    ax.set(xlim=(0, 1), yscale="log", xlabel="x", ylabel="$E_k$", title="Большая из двух абсолютных ошибок в узле")
    ax.grid(alpha=0.25)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=4, frameon=False)
    fig.savefig(output / f"{problem}.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(output, problem, grids, maxima):
    start = 1 if problem == "linear" else 0
    N = grids[start:]
    fig, ax = plt.subplots(figsize=(9, 4.9))
    for method, values in maxima.items():
        draw_curve(ax, method, N, values[start:])
    ax.set(xscale="log", yscale="log", xlabel="Число шагов N", ylabel="$E_{max}$")
    ax.set_xticks(N, labels=N)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.savefig(output / f"{problem}_convergence.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def plot_cost(output, problem, times, maxima):
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHODS:
        draw_curve(ax, method, times[method], maxima[method])
    ax.set(xscale="log", yscale="log", xlabel="Медиана времени решения, мс", ylabel="Максимальная ошибка по сетке")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.savefig(output / f"{problem}_cost.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
