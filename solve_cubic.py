import numpy as np

def solve_cubic(c, alpha):
    """
    Find the unique real root z of
        z^3 - alpha * z^2 = c
    with c > 0.
    """
    z = alpha / 3.0
    alpha3 = alpha**3
    delta = c**2 + 4.0 * alpha3 * c / 27.0
    sq_delta = np.sqrt(delta)

    b = 0.5 * c + alpha3 / 27.0

    z = z + np.cbrt(b + 0.5 * sq_delta)
    z = z + np.cbrt(b - 0.5 * sq_delta)
    return z
