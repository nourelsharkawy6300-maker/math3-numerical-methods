import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp

from methods.bisection import bisection
from methods.lagrange import get_polynomial_coeffs, lagrange_interpolation
from methods.linear_regression import linear_regression
from methods.modified_secant import modified_secant
from methods.secant import secant_method
from utils import parse_function, parse_points, safe_plot_curve

st.set_page_config(
    page_title="Math 3 | Numerical Methods",
    layout="wide",
)


# ---------- Plotting Helpers ----------
def plot_root_finding(f_num, root, ref_points, title):
    all_x = [p for p in ref_points if np.isfinite(p)] + ([root] if np.isfinite(root) else [])
    x_min, x_max = min(all_x), max(all_x)
    pad = max((x_max - x_min) * 0.4, 1.5)

    x_vals, y_vals = safe_plot_curve(f_num, x_min - pad, x_max + pad)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(0, color="#64748B", linewidth=1, linestyle="--")
    ax.axvline(0, color="#CBD5E1", linewidth=0.8)
    ax.plot(x_vals, y_vals, color="#1F4E79", linewidth=2, label="f(x)")

    try:
        y_root = float(f_num(root))
        if np.isfinite(y_root):
            ax.scatter([root], [y_root], color="#DC2626", zorder=5, s=60, label=f"Root ~ {root:.5f}")
    except Exception:
        pass

    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_lagrange(x_pts, y_pts, coeffs, target_x, target_y):
    all_x = list(x_pts) + [target_x]
    x_min, x_max = min(all_x), max(all_x)
    pad = max((x_max - x_min) * 0.2, 0.5)

    x_curve = np.linspace(x_min - pad, x_max + pad, 300)
    y_curve = np.polyval(coeffs, x_curve)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_curve, y_curve, color="#1F4E79", linewidth=2, label="Lagrange Polynomial P(x)")
    ax.scatter(x_pts, y_pts, color="#0F172A", zorder=5, s=50, label="Data Points")
    ax.scatter([target_x], [target_y], color="#DC2626", zorder=6, s=75, label=f"P({target_x}) ~ {target_y:.4f}")

    ax.set_title("Lagrange Interpolation Curve", fontsize=11, pad=10)
    ax.set_xlabel("x")
    ax.set_ylabel("P(x)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_regression(x_pts, y_pts, a0, a1, predict_x=None, predict_y=None):
    all_x = list(x_pts) + ([predict_x] if predict_x is not None else [])
    x_min, x_max = min(all_x), max(all_x)
    pad = max((x_max - x_min) * 0.15, 0.5)

    x_line = np.linspace(x_min - pad, x_max + pad, 200)
    y_line = a0 + a1 * x_line

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(x_pts, y_pts, color="#0F172A", zorder=5, s=50, label="Data Points")
    ax.plot(x_line, y_line, color="#1F4E79", linewidth=2, label=f"y = {a0:.4f} + {a1:.4f}x")

    if predict_x is not None and predict_y is not None:
        ax.scatter([predict_x], [predict_y], color="#DC2626", zorder=6, s=75, label=f"Prediction ({predict_x}, {predict_y:.4f})")

    ax.set_title("Linear Regression Fit", fontsize=11, pad=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    return fig


# ---------- Display Helpers (GUI-only) ----------
def build_lagrange_table(x_pts, y_pts, target_x):
    n = len(x_pts)
    rows = []
    weights_sum = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (target_x - x_pts[j]) / (x_pts[i] - x_pts[j])
        weights_sum += L_i
        rows.append({"i": i, "x_i": x_pts[i], "f(x_i)": y_pts[i], "L_i(x)": L_i, "L_i(x) * f(x_i)": L_i * y_pts[i]})
    return rows, weights_sum


def coeffs_to_latex(coeffs):
    x_sym = sp.symbols("x")
    deg = len(coeffs) - 1
    expr = sum(round(float(c), 4) * (x_sym ** (deg - i)) for i, c in enumerate(coeffs) if abs(c) > 1e-9)
    return sp.latex(expr)


# ---------- Example Loaders ----------
def init_defaults():
    defaults = {
        "bis_func": "x**3 - x - 2", "bis_xl": 1.0, "bis_xu": 2.0, "bis_tol": 0.005, "bis_iter": 50,
        "sec_func": "exp(-x) - x", "sec_x0": 0.0, "sec_x1": 1.0, "sec_tol": 0.01, "sec_iter": 50,
        "mod_func": "exp(-x) - x", "mod_x0": 1.0, "mod_delta": 0.01, "mod_tol": 0.01, "mod_iter": 50,
        "lag_x": "1, 2, 3, 4", "lag_y": "1, 4, 9, 16", "lag_target": 2.5,
        "reg_x": "1, 2, 3, 4, 5, 6, 7", "reg_y": "0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5", "reg_pred": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_example(method_key):
    examples = {
        "bis": {"bis_func": "x**3 - x - 2", "bis_xl": 1.0, "bis_xu": 2.0, "bis_tol": 0.005, "bis_iter": 50},
        "sec": {"sec_func": "exp(-x) - x", "sec_x0": 0.0, "sec_x1": 1.0, "sec_tol": 0.01, "sec_iter": 50},
        "mod": {"mod_func": "exp(-x) - x", "mod_x0": 1.0, "mod_delta": 0.01, "mod_tol": 0.01, "mod_iter": 50},
        "lag": {"lag_x": "1, 4, 6", "lag_y": "0, 1.386294, 1.791759", "lag_target": 2.0},
        "reg": {"reg_x": "1, 2, 3, 4, 5, 6, 7", "reg_y": "0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5", "reg_pred": "4.5"},
    }
    for k, v in examples[method_key].items():
        st.session_state[k] = v


init_defaults()

# ---------- Sidebar ----------
st.sidebar.title("Math 3 Project")
st.sidebar.caption("Numerical Methods Solver")

method = st.sidebar.radio(
    "Select Method",
    [
        "Bisection Method",
        "Secant Method",
        "Modified Secant Method",
        "Lagrange Interpolation",
        "Linear Regression",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Supported Syntax**")
st.sidebar.caption("Use `x` as the variable: `x**3 - x - 2`, `x^2 - 4`, `sin(x)`, `cos(x)`, `exp(-x)`, `log(x)`, `sqrt(x)`.")


def render_root_output(root, iterations, final_error, converged, message, rows, f_num, ref_points, plot_title, err_suffix="%"):
    if converged:
        st.success(message)
    else:
        st.warning(message)

    c1, c2, c3 = st.columns(3)
    c1.metric("Approximate Root", f"{root:.6f}")
    c2.metric("Iterations", iterations)
    err_text = f"{final_error:.6f}{err_suffix}" if final_error is not None else "N/A"
    c3.metric("Final Error", err_text)

    fig = plot_root_finding(f_num, root, ref_points, plot_title)
    st.pyplot(fig)
    plt.close(fig)

    if rows:
        st.subheader("Iteration Table")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------- 1. Bisection ----------
if method == "Bisection Method":
    st.title("Bisection Method")
    st.latex(r"x_r = \frac{x_l + x_u}{2}")

    col_func, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_func:
        func_str = st.text_input("Function f(x)", key="bis_func")
    with col_btn:
        st.button("Load Example", on_click=load_example, args=("bis",), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    xl = c1.number_input("Lower limit (xl)", key="bis_xl", format="%.4f")
    xu = c2.number_input("Upper limit (xu)", key="bis_xu", format="%.4f")
    tol = c3.number_input("Tolerance", key="bis_tol", min_value=0.000001, format="%.5f")
    max_iter = c4.number_input("Max Iterations", key="bis_iter", min_value=1, step=1)

    if st.button("Calculate", type="primary"):
        try:
            _, f_num, latex_str = parse_function(func_str)
            st.latex(f"f(x) = {latex_str}")
            xr, iters, err, rows = bisection(f_num, xl, xu, tol, int(max_iter))
            converged = err <= tol
            msg = "Converged successfully." if converged else "Maximum iterations reached."
            render_root_output(xr, iters, err, converged, msg, rows, f_num, [xl, xu], "Bisection Method", err_suffix="")
        except Exception as e:
            st.error(str(e))


# ---------- 2. Secant ----------
elif method == "Secant Method":
    st.title("Secant Method")
    st.latex(r"x_{i+1} = x_i - \frac{f(x_i)(x_i - x_{i-1})}{f(x_i) - f(x_{i-1})}")

    col_func, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_func:
        func_str = st.text_input("Function f(x)", key="sec_func")
    with col_btn:
        st.button("Load Example", on_click=load_example, args=("sec",), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    x0 = c1.number_input("First guess (x0)", key="sec_x0", format="%.4f")
    x1 = c2.number_input("Second guess (x1)", key="sec_x1", format="%.4f")
    tol = c3.number_input("Tolerance (%)", key="sec_tol", min_value=0.000001, format="%.4f")
    max_iter = c4.number_input("Max Iterations", key="sec_iter", min_value=1, step=1)

    if st.button("Calculate", type="primary"):
        try:
            _, f_num, latex_str = parse_function(func_str)
            st.latex(f"f(x) = {latex_str}")
            root, iters, err, converged, rows, msg = secant_method(f_num, x0, x1, tol, int(max_iter))
            render_root_output(root, iters, err, converged, msg, rows, f_num, [x0, x1], "Secant Method")
        except Exception as e:
            st.error(str(e))


# ---------- 3. Modified Secant ----------
elif method == "Modified Secant Method":
    st.title("Modified Secant Method")
    st.latex(r"x_{i+1} = x_i - \frac{\delta x_i \, f(x_i)}{f(x_i + \delta x_i) - f(x_i)}")

    col_func, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_func:
        func_str = st.text_input("Function f(x)", key="mod_func")
    with col_btn:
        st.button("Load Example", on_click=load_example, args=("mod",), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    x0 = c1.number_input("Initial guess (x0)", key="mod_x0", format="%.4f")
    delta = c2.number_input("Delta", key="mod_delta", format="%.5f")
    tol = c3.number_input("Tolerance (%)", key="mod_tol", min_value=0.000001, format="%.4f")
    max_iter = c4.number_input("Max Iterations", key="mod_iter", min_value=1, step=1)

    if st.button("Calculate", type="primary"):
        try:
            _, f_num, latex_str = parse_function(func_str)
            st.latex(f"f(x) = {latex_str}")
            root, rows, converged, err = modified_secant(f_num, x0, delta, tol, int(max_iter))
            msg = "Converged successfully." if converged else "Method did not converge."
            render_root_output(root, len(rows), err, converged, msg, rows, f_num, [x0], "Modified Secant Method")
        except Exception as e:
            st.error(str(e))


# ---------- 4. Lagrange Interpolation ----------
elif method == "Lagrange Interpolation":
    st.title("Lagrange Interpolation")
    st.latex(r"P(x) = \sum_{i=0}^{n-1} L_i(x)\, f(x_i), \quad L_i(x) = \prod_{j \neq i} \frac{x - x_j}{x_i - x_j}")

    col_btn = st.columns([4, 1])[1]
    with col_btn:
        st.button("Load Example", on_click=load_example, args=("lag",), use_container_width=True)

    c1, c2 = st.columns(2)
    x_text = c1.text_input("x values (comma or space separated)", key="lag_x")
    y_text = c2.text_input("f(x) values (comma or space separated)", key="lag_y")
    target_x = st.number_input("Target x", key="lag_target", format="%.4f")

    if st.button("Calculate", type="primary"):
        try:
            x_pts = parse_points(x_text)
            y_pts = parse_points(y_text)
            result = lagrange_interpolation(x_pts, y_pts, target_x, show_steps=False)
            coeffs = get_polynomial_coeffs(x_pts, y_pts)
            rows, weights_sum = build_lagrange_table(x_pts, y_pts, target_x)

            if target_x < min(x_pts) or target_x > max(x_pts):
                st.warning("Target x is outside the given data range (Extrapolation).")

            m1, m2, m3 = st.columns(3)
            m1.metric(f"P({target_x})", f"{result:.6f}")
            m2.metric("Polynomial Degree", len(x_pts) - 1)
            m3.metric("Sum of Weights", f"{weights_sum:.4f}")

            st.markdown("**Interpolating Polynomial:**")
            st.latex(f"P(x) = {coeffs_to_latex(coeffs)}")

            fig = plot_lagrange(x_pts, y_pts, coeffs, target_x, result)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Lagrange Terms Table")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(str(e))


# ---------- 5. Linear Regression ----------
elif method == "Linear Regression":
    st.title("Linear Regression (Least Squares)")
    st.latex(r"y = a_0 + a_1 x")

    col_btn = st.columns([4, 1])[1]
    with col_btn:
        st.button("Load Example", on_click=load_example, args=("reg",), use_container_width=True)

    c1, c2 = st.columns(2)
    x_text = c1.text_input("X values (comma or space separated)", key="reg_x")
    y_text = c2.text_input("Y values (comma or space separated)", key="reg_y")
    pred_text = st.text_input("Predict Y at X (optional)", key="reg_pred", placeholder="Leave empty if not needed")

    if st.button("Calculate", type="primary"):
        try:
            x_pts = parse_points(x_text)
            y_pts = parse_points(y_text)
            predict_x = float(pred_text.strip()) if pred_text.strip() else None

            a0, a1 = linear_regression(x_pts, y_pts)
            predicted_y = (a0 + a1 * predict_x) if predict_x is not None else None

            y_mean = sum(y_pts) / len(y_pts)
            ss_tot = sum((y - y_mean) ** 2 for y in y_pts)
            ss_res = sum((y - (a0 + a1 * x)) ** 2 for x, y in zip(x_pts, y_pts))
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 1.0
            rows = [{"x": x, "y": y, "x^2": x * x, "x * y": x * y, "y_predicted": a0 + a1 * x} for x, y in zip(x_pts, y_pts)]

            m1, m2, m3 = st.columns(3)
            m1.metric("Intercept (a0)", f"{a0:.6f}")
            m2.metric("Slope (a1)", f"{a1:.6f}")
            m3.metric("R^2 (Fit Quality)", f"{r_squared:.6f}")

            sign = "+" if a1 >= 0 else "-"
            st.latex(f"y = {a0:.4f} {sign} {abs(a1):.4f}x")

            if predicted_y is not None:
                st.info(f"Predicted value at x = {predict_x}: **y ~ {predicted_y:.6f}**")

            fig = plot_regression(x_pts, y_pts, a0, a1, predict_x, predicted_y)
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Calculation Table")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(str(e))