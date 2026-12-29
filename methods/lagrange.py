import numpy as np


def lagrange_interpolation(x_points, y_points, target_x):
    if len(x_points) != len(y_points):
        raise ValueError("x and y must have the same number of points.")
    if len(x_points) < 2:
        raise ValueError("Need at least 2 points for interpolation.")
    if len(set(x_points)) != len(x_points):
        raise ValueError("Duplicate x values found; x values must be unique.")

    n = len(x_points)
    result = 0.0

    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (target_x - x_points[j]) / (x_points[i] - x_points[j])
        result += L_i * y_points[i]

    return result


def get_polynomial_coeffs(x_points, y_points):
    n = len(x_points)
    total_poly = np.zeros(n)

    for i in range(n):
        roots = [x_points[j] for j in range(n) if j != i]
        denom = 1.0
        for j in range(n):
            if i != j:
                denom *= (x_points[i] - x_points[j])
        total_poly += (y_points[i] / denom) * np.poly(roots)

    return total_poly