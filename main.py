"""Вариант 12. Неявные методы Рунге–Кутты для жестких систем ОДУ"""

import csv
import math
from pathlib import Path

import numpy as np


# В обозначениях (4.8) b задает связи между стадиями, c — веса приращений
METHODS = {
    "euler": ([[1.0]], [1.0]),
    "trapezoid": ([[0.0, 0.0], [1/2, 1/2]], [1/2, 1/2]),
    "radau": ([[5/12, -1/12], [3/4, 1/4]], [3/4, 1/4]),
}


# Линейная система с двумя скоростями затухания
def linear(y):
    return np.array([-y[0], 999 * y[0] - 1000 * y[1]])


def linear_jacobian(_):
    return np.array([[-1, 0], [999, -1000]])


def linear_exact(x):
    return np.column_stack((np.exp(-x), np.exp(-x) - np.exp(-1000 * x)))


# Нелинейная задача Капса при ε = 0,001
def kaps(y):
    return np.array([-1002 * y[0] + 1000 * y[1]**2, y[0] - y[1] - y[1]**2])


def kaps_jacobian(y):
    return np.array([[-1002, 2000 * y[1]], [1, -1 - 2 * y[1]]])


def kaps_exact(x):
    return np.column_stack((np.exp(-2 * x), np.exp(-x)))


# LU-разложение с выбором главного элемента из ЛР1 для поправки Ньютона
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


def rk_step(F, J, y, h, method, tol=1e-13, max_iter=10):
    b, c = METHODS[method]
    s, n = len(c), len(y)
    # Начальное приближение для всех стадий берем в известном узле
    K = np.tile(h * F(y), (s, 1))
    for iteration in range(max_iter + 1):
        # K уже содержит h, поэтому в аргументе F второй множитель h не нужен
        Y = np.tile(y, (s, 1))
        for i in range(s):
            for j in range(s):
                Y[i] += b[i][j] * K[j]
        R = np.array([K[i] - h * F(Y[i]) for i in range(s)])
        residual = np.max(np.abs(R))
        if residual <= tol:
            # Принимаем шаг только после проверки всех уравнений стадий
            return y + sum(c[i] * K[i] for i in range(s)), iteration, residual
        if iteration == max_iter:
            raise RuntimeError(f"Метод Ньютона не сошелся, невязка {residual:.3e}")

        # В методе Ньютона из ЛР2 неизвестными теперь служат все стадии сразу
        # Блок (i,j) матрицы производных R равен δ_ij I − h b_ij J(Y_i)
        D = np.eye(s * n)
        for i in range(s):
            J_i = J(Y[i])
            for j in range(s):
                D[i*n:(i+1)*n, j*n:(j+1)*n] -= h * b[i][j] * J_i
        delta = lup_solve(D, -R.ravel())
        K += delta.reshape(s, n)


def solve(F, J, y0, N, method):
    # Обе задачи рассматриваем на отрезке [0, 1]
    h = 1.0 / N
    x = np.arange(N + 1) * h
    y = np.empty((N + 1, len(y0)))
    y[0] = y0
    iterations = np.zeros(N + 1, dtype=int)
    residuals = np.zeros(N + 1)
    for k in range(N):
        y[k+1], iterations[k+1], residuals[k+1] = rk_step(F, J, y[k], h, method)
    return x, y, iterations, residuals


def save_solution(path, x, y, U, E, iterations, residuals):
    with path.open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(["x", "y1", "y2", "U1", "U2", "E", "newton", "residual"])
        rows.writerows(zip(x, y[:, 0], y[:, 1], U[:, 0], U[:, 1], E, iterations, residuals))


def main():
    from plots import plot_solution, plot_convergence

    output = Path(__file__).with_name("results")
    output.mkdir(exist_ok=True)
    # Общий шаг h = 0,01 для графиков, в линейной задаче характерное время равно 0,001
    problems = [
        (linear, linear_jacobian, linear_exact, [1, 0], [100, 1000, 2000, 4000, 8000, 16000]),
        (kaps, kaps_jacobian, kaps_exact, [1, 1], [100, 200, 400, 800, 1600, 3200]),
    ]
    with (output / "errors.csv").open("w", newline="", encoding="utf-8") as file:
        errors = csv.writer(file)
        errors.writerow(["problem", "method", "N", "h", "E_max", "x_max", "E_end",
                         "p", "newton_total", "newton_max", "residual_max"])
        for F, J, exact, y0, grids in problems:
            solutions, maxima = {}, {}
            print(f"\n{F.__name__}, y(0) = {y0}")
            print("Метод          N       E_max       x_max      E_end       p    Поправок")
            for method in METHODS:
                maxima[method] = []
                for i, N in enumerate(grids):
                    x, y, iterations, residuals = solve(F, J, y0, N, method)
                    # Точное решение используем только после прохода по всей сетке
                    U = exact(x)
                    E = np.max(np.abs(y - U), axis=1)
                    k = np.argmax(E)
                    # Сравниваем соседние сетки с двукратным уменьшением шага
                    p = ""
                    if i > 0 and N == 2 * grids[i-1]:
                        p = math.log2(maxima[method][-1] / E[k])
                    maxima[method].append(E[k])
                    errors.writerow([F.__name__, method, N, 1/N, E[k], x[k], E[-1], p,
                                     iterations.sum(), iterations.max(), residuals.max()])
                    order = f"{p:.3f}" if p != "" else "    —"
                    print(f"{method:11} {N:5}   {E[k]:.5e}   {x[k]:.5f}   {E[-1]:.5e}"
                          f"   {order}   {iterations.sum():6}")
                    if i == 0:
                        x_main = x
                        solutions[method] = (y, E)
                        path = output / f"{F.__name__}_{method}.csv"
                        save_solution(path, x, y, U, E, iterations, residuals)
            plot_solution(output, F.__name__, exact, x_main, solutions)
            plot_convergence(output, F.__name__, grids, maxima)


if __name__ == "__main__":
    main()
