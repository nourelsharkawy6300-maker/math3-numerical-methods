import numpy as np


def lagrange_interpolation(x_points, y_points, target_x, show_steps=True):
    if len(x_points) != len(y_points):
        raise ValueError("x and y must have the same number of points.")
    if len(x_points) < 2:
        raise ValueError("Need at least 2 points for interpolation.")
    if len(set(x_points)) != len(x_points):
        raise ValueError("Duplicate x values found; x values must be unique.")

    n = len(x_points)
    result = 0.0
    weights_sum = 0.0

    if show_steps:
        print(f"\nLagrange Interpolation (Degree {n - 1}) at x = {target_x}")
        print(f"{'i':<4} {'x_i':<8} {'f(x_i)':<10} {'L_i(x)':<12} {'L_i(x) * f(x_i)'}")
        print("-" * 52)

    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (target_x - x_points[j]) / (x_points[i] - x_points[j])

        term = L_i * y_points[i]
        result += term
        weights_sum += L_i

        if show_steps:
            print(f"{i:<4} {x_points[i]:<8} {y_points[i]:<10} {L_i:<12.5f} {term:.5f}")

    if show_steps:
        print("-" * 52)
        print(f"Sum of weights = {weights_sum:.4f}")
        if target_x < min(x_points) or target_x > max(x_points):
            print("Warning: target x is outside the data range (extrapolation).")
        print(f"f({target_x}) ~ {result:.4f}\n")

    return result


def get_polynomial_coeffs(x_points, y_points):
    # calculates standard polynomial coefficients from highest degree to constant
    n = len(x_points)
    total_poly = np.zeros(n)

    for i in range(n):
        roots = [x_points[j] for j in range(n) if j != i]
        num_poly = np.poly(roots)

        denom = 1.0
        for j in range(n):
            if i != j:
                denom *= (x_points[i] - x_points[j])

        total_poly += (y_points[i] / denom) * num_poly

    return total_poly


if __name__ == "__main__":
    x = list(map(float, input("Enter x values (space separated): ").replace(",", " ").split()))
    y = list(map(float, input("Enter f(x) values (space separated): ").replace(",", " ").split()))
    xp = float(input("Enter target x: "))

    yp = lagrange_interpolation(x, y, xp)

    coeffs = get_polynomial_coeffs(x, y)
    print("Polynomial P(x):")
    print(np.poly1d(np.round(coeffs, 5)))