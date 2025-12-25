import numpy as np
from numpy.linalg import eig, norm
from solve_cubic import *


def grad_hg_star(V, alpha, beta, sigma, mu_init, params):
    """
    Gradient of the conjugate of the Gram kernel (hg*), using an inner
    NoLips iteration with the universal quartic kernel.

    Parameters
    ----------
    V : ndarray (n, r)
    alpha, beta, sigma : float
        Coefficients of the Gram kernel.
    mu_init : ndarray (r,)
        Warm start for the inner variable mu.
    params : dict
        Must contain:
          - 'gram_inner_tol'
          - 'gram_max_iter'

    Returns
    -------
    output : ndarray, same shape as V
        Value of grad(hg*)(V).
    mu : ndarray (r,)
        Final value of inner variable mu (for warm start).
    """

    # eigendecomposition of V^T V
    gramV = V.T @ V                          # (r, r)
    D, P = eig(gramV)                        # gramV = P diag(D) P^{-1}
    # В MATLAB eig(gramV) -> [P,D] с D диагональная; тут D — вектор собственных значений
    # Для симметричной матрицы eig == eigh, но оставим так.
    eta = np.sqrt(D.real)                    # предполагаем неотрицательные спектры

    inner_tol = params["gram_inner_tol"]
    max_it = params["gram_max_iter"]

    mu = mu_init.copy()
    alpha_u = alpha + 3.0 * beta
    sigma_u = sigma

    if alpha > 0.0:
        for it in range(1, max_it + 1):
            n_mu = norm(mu)**2

            grad_phi = alpha * n_mu * mu + beta * mu**3
            grad_phi = grad_phi + sigma * mu - eta
            grad_h = (alpha + 3.0 * beta) * n_mu * mu + sigma * mu
            v = grad_h - grad_phi

            z = solve_cubic(norm(v)**2 * (alpha + 3.0 * beta), sigma)
            mu = v / z

            # stopping criterion
            if norm(grad_phi) / norm(eta) < inner_tol:
                break

        Z_eigvals = mu**2
        diag_inv = beta * Z_eigvals + alpha * np.sum(Z_eigvals) + sigma
        fac_inv = P @ np.diag(1.0 / diag_inv) @ np.linalg.inv(P)
        output = V @ fac_inv
    else:
        # alpha == 0 case
        eig_z = solve_cubic(D * beta, sigma)     # D — вектор собственных значений
        fac_inv = P @ np.diag(1.0 / eig_z) @ np.linalg.inv(P)
        output = V @ fac_inv

    return output, mu
