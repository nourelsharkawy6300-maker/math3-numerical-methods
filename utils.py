import numpy as np
import sympy as sp


def parse_function(func_str: str):
    if not func_str or not func_str.strip():
        raise ValueError("Please enter a function f(x).")

    cleaned = func_str.strip().replace("^", "**")
    x = sp.symbols("x")

    try:
        expr = sp.sympify(cleaned, locals={"x": x, "e": sp.E, "pi": sp.pi})
    except Exception:
        raise ValueError("Invalid function syntax. Example: x**3 - x - 2 or sin(x) - 0.5")

    extra_symbols = expr.free_symbols - {x}
    if extra_symbols:
        names = ", ".join(str(s) for s in extra_symbols)
        raise ValueError(f"Use 'x' as the only variable in f(x). Found: {names}")

    f_num = sp.lambdify(x, expr, "math")
    return expr, f_num, sp.latex(expr)


def parse_points(text: str):
    if not text or not text.strip():
        raise ValueError("Please enter numeric values.")

    parts = text.replace(",", " ").split()
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError("All values must be valid numbers separated by spaces or commas.")


def safe_plot_curve(f_num, x_min: float, x_max: float, num_points: int = 300):
    x_vals = np.linspace(x_min, x_max, num_points)
    y_vals = []
    for val in x_vals:
        try:
            y = float(f_num(float(val)))
            if np.isfinite(y) and abs(y) < 1e6:
                y_vals.append(y)
            else:
                y_vals.append(np.nan)
        except Exception:
            y_vals.append(np.nan)
    return x_vals, np.array(y_vals, dtype=float)