def bisection(f, xl, xu, tolerance, max_iter=100):
    fl = f(xl)
    fu = f(xu)
    if fl * fu > 0:           # fl & fu must have different signs
        raise ValueError("NO root in this interval")

    iteration = 1
    xr = (xl + xu) / 2
    error = abs(xr - xl)
    results = []

    while error > tolerance and iteration <= max_iter:
        results.append({
            "Iteration": iteration,
            "xl": xl,
            "xu": xu,
            "xr": xr,
            "error": error,
        })
        fr = f(xr)
        if fr * fl < 0:
            xu = xr
            fu = fr
        elif fr * fu < 0:
            xl = xr
            fl = fr
        else:
            error = 0.0
            break
        old_xr = xr
        xr = (xl + xu) / 2
        if xr != 0:
            error = abs((xr - old_xr) / xr)
        else:
            error = abs(xr - old_xr)
        iteration += 1

    return xr, iteration, error, results