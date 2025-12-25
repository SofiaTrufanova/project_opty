import numpy as np
from scipy import sparse
import time
from grad_hg_star import *
from grad_h_star import *
from grad_h import *
from RMSE import *
from Dh import *


def bg_dist_completion(Is, Js, knownDists, Y, trueDists, params):
    """
    Python version of bg_dist_completion.m

    Parameters
    ----------
    Is, Js : 1D int arrays, shape (m,)
        Indices i,j of observed distances (1-based in MATLAB, assumed 0-based here).
    knownDists : 1D float array, shape (m,)
        Observed distances d_ij.
    Y : 2D float array, shape (n, r)
        Initial embedding matrix.
    trueDists : 1D float array
        True distances (for RMSE monitoring).
    params : dict
        Same fields as MATLAB struct 'params'. Must at least contain:
          maxiter, sig_A, ls_maxiter, max_step, tol, vtol, verb,
          monitor_rmse, monitor_interval,
          alpha, beta, sigma,
          and optional:
          EIJ, gram_inner_tol, gram_max_iter, etc.

    Returns
    -------
    Y : 2D array
        Final embedding matrix.
    infos : dict
        Contains 'costs', 'sqnormgrad', 'linesearch', 'time',
        'rmse', 'rmse_time', 'iter'.
    """

    # ---- helper access to params (MATLAB DefaultParams analogue) ----
    def get_param(name, default=None):
        return params.get(name, default)

    maxiter = get_param("maxiter")
    sig_A = get_param("sig_A")
    ls_maxiter = get_param("ls_maxiter")
    max_step = get_param("max_step")
    tol = get_param("tol")
    vtol = get_param("vtol")
    verb = get_param("verb", False)

    monitor_rmse = get_param("monitor_rmse", False)
    monitor_interval = get_param("monitor_interval", 1)

    alpha = get_param("alpha")
    beta = get_param("beta")
    sigma = get_param("sigma")

    gram_knl = beta > 0.0

    # Problem size
    n, r = Y.shape

    # Data size
    m = len(knownDists)

    # Fixed matrix EIJ
    if "EIJ" in params:
        EIJ = params["EIJ"]
    else:
        # MATLAB: speye(n); EIJ = EIJ(:,Is) - EIJ(:,Js);
        # В MATLAB Is,Js — 1-based; в Python предполагаем 0-based.
        eye = sparse.eye(n, format="csc")
        EIJ = eye[:, Is] - eye[:, Js]

    # Initial cost
    Z = EIJ.T @ Y                 # shape (m, r)
    estimDists = np.sum(Z**2, axis=1)
    errors = estimDists - knownDists
    mean_knownDists = np.mean(knownDists**2)

    S = sparse.diags(2 * errors / m)  # (m,m)
    grad_init = EIJ @ (S @ Z)
    gradientNorm_init = np.linalg.norm(grad_init, "fro")**2

    cost = np.mean(errors**2)

    if verb:
        print(f"[{0:04d}] cost = {cost:g}")

    infos = {}
    infos["costs"] = np.zeros(maxiter + 1)
    infos["costs"][0] = cost
    infos["sqnormgrad"] = []
    infos["linesearch"] = []
    infos["time"] = [0.0]
    infos["rmse"] = [RMSE(Y, trueDists)]
    infos["rmse_time"] = [0.0]

    time_init = time.process_time()

    mu = np.zeros(r)

    # ---- main loop ----
    for iter_ in range(1, maxiter + 1):
        S = sparse.diags(2 * errors / m)

        # gradient
        grad_Y = EIJ @ (S @ Z)
        gradientNorm = np.linalg.norm(grad_Y, "fro")**2
        infos["sqnormgrad"].append(gradientNorm)

        # adaptive max_step (Mishra)
        if iter_ > 1:
            if s == 1:
                max_step = 2 * max_step
            elif s >= 3:
                max_step = 2 * stepSize
            else:
                # s == 2: do nothing
                pass

        # line-search
        Yt = Y.copy()
        stepSize = max_step

        for s in range(1, ls_maxiter + 1):
            # Bregman step
            P = grad_h(Yt, alpha, beta, sigma) - stepSize * grad_Y

            if gram_knl:
                Y, mu = grad_hg_star(P, alpha, beta, sigma, mu, params)
            else:
                Y = grad_h_star(P, alpha, beta, sigma)

            # new cost
            Z = EIJ.T @ Y
            estimDists = np.sum(Z**2, axis=1)
            errors = estimDists - knownDists
            newcost = np.mean(errors**2)

            # Armijo
            diff_cost = newcost - cost
            lin_part = np.sum(grad_Y * (Y - Yt))
            diff_part = Dh(Y, Yt, alpha, beta, sigma)
            armijo = diff_cost <= lin_part + diff_part / stepSize

            if armijo:
                break
            else:
                stepSize /= 2.0

        # centering
        Y = Y - np.mean(Y, axis=0, keepdims=True)

        if monitor_rmse and (iter_ % monitor_interval == 0):
            current_rmse = RMSE(Y, trueDists)
            infos["rmse_time"].append(time.process_time() - time_init)
            infos["rmse"].append(current_rmse)

        infos["costs"][iter_] = newcost
        infos["time"].append(time.process_time() - time_init)
        infos["linesearch"].append(s)

        if verb:
            print(
                f"[BG][{iter_:04d}] cost = {newcost:g}, "
                f"grad norm = {gradientNorm:g}, #linesearch = {s:g}, "
                f"stepsize = {stepSize:g}"
            )

        # stopping
        if (gradientNorm / gradientNorm_init) < tol or abs(cost - newcost) / cost < vtol:
            print("Stopping criterion reached")
            break

        cost = newcost

    infos["costs"] = infos["costs"][: iter_ + 1]
    infos["iter"] = iter_

    if iter_ >= maxiter:
        print("Warning: maximum number of iterations has been reached.")

    return Y, infos
