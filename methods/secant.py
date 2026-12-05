def secant_method(f_num, x0, x1, tol, max_iter):
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Error: Tolerance and maximum iteration must be positive !")

    results = []
    converged = False
    x2 = x1
    error = None
    message = "Method did not converge !"

    for i in range(max_iter):
        f0 = f_num(x0)
        f1 = f_num(x1)
        if f1 - f0 == 0:
            raise ValueError("Error: Division by zero!")
        x2 = x1 - (f1 * (x1 - x0)) / (f1 - f0)
        if f_num(x2) == 0:
            error = 0
            results.append({"Iteration": i + 1, "x0": x0, "x1": x1, "x2": x2, "Relative Approximate Error(%)": error})
            converged = True
            message = "Converged successfully."
            break
        if x2 == 0:
            results.append({"Iteration": i + 1, "x0": x0, "x1": x1, "x2": x2, "Relative Approximate Error(%)": None})
            message = "Undefined error (x2 = 0)."
            break
        error = abs((x2 - x1) / x2) * 100
        results.append({"Iteration": i + 1, "x0": x0, "x1": x1, "x2": x2, "Relative Approximate Error(%)": error})
        if error < tol:
            converged = True
            message = "Converged successfully."
            break
        x0 = x1
        x1 = x2

    return x2, i + 1, error, converged, results, message