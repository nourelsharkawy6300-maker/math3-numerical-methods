def modified_secant(f, x, delta, es, max_iter):
    results = []
    converged = False
    x_new = x
    error = None

    if max_iter <= 0:
        raise ValueError("Maximum iterations must be greater than zero.")

    for i in range(0, max_iter):
        fx = f(x)
        x_delta = x + delta * x
        fx_delta = f(x_delta)
        if fx_delta - fx != 0:
            x_new = x - ((delta * x * fx) / (fx_delta - fx))

            if x_new != 0:
                error = abs(((x_new - x) / x_new) * 100)
                results.append({
                    "Iteration": i + 1,
                    "x_old": x,
                    "f(x)": fx,
                    "x+delta*x": x_delta,
                    "f(x+delta*x)": fx_delta,
                    "x_new": x_new,
                    "Error (%)": error,
                })
                x = x_new

                if error <= es:
                    converged = True
                    break
            else:
                raise ValueError("New value x_new became 0; cannot divide by zero.")
        else:
            raise ValueError("Division by zero: f(x + delta*x) - f(x) = 0.")

    return x_new, results, converged, error