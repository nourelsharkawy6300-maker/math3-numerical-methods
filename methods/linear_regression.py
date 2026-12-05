# algorithm.py
# This file contains the calculations for Linear Regression.

def linear_regression(x_values, y_values):
    # Make sure X and Y have the same number of values
    if len(x_values) != len(y_values):
        raise ValueError("The number of X values must equal the number of Y values.")

    n = len(x_values)

    if n < 2:
        raise ValueError("Please enter at least two data points.")

    sum_x = sum(x_values)
    sum_y = sum(y_values)
    sum_x2 = sum(x * x for x in x_values)
    sum_xy = sum(x * y for x, y in zip(x_values, y_values))

    denominator = n * sum_x2 - (sum_x ** 2)

    if denominator == 0:
        raise ValueError("Cannot calculate the line because all X values are equal.")

    # Slope (a1)
    a1 = (n * sum_xy - sum_x * sum_y) / denominator

    # Intercept (a0)
    x_mean = sum_x / n
    y_mean = sum_y / n
    a0 = y_mean - (a1 * x_mean)

    return a0, a1