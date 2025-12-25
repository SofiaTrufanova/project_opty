import numpy as np
from grad_hg_star import *
from solve_cubic import *


def grad_h_star(P, alpha, beta, sigma):
    """
    Mirror map for the general quartic kernel.

    Solves:  X = argmin_X h(X) - <P, X>

    If beta == 0: reduces to norm quartic kernel.
    Otherwise, delegates to Gram‑kernel mirror map grad_hg_star.
    """
    if beta == 0.0:
        # solve_cubic(c, sigma) should return scalar z solving z^2 (z - sigma) = c
        z = solve_cubic(alpha * np.linalg.norm(P, 'fro')**2, sigma)
        return P / z
    else:
        return grad_hg_star(P, alpha, beta, sigma)
