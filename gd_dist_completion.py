import numpy as np
from scipy import sparse
import time
from RMSE import *
from DefaultParams import *


def gd_dist_completion(Is, Js, knownDists, Y, trueDists, params):
    """
    Gradient-descent EDM completion with Armijo line search.
    Python version of gd_dist_completion.m
    """
    n = Y.shape[0]
    m = len(knownDists)

    params = DefaultParams(params)
    maxiter    = params["maxiter"]
    sig_A      = params["sig_A"]
    ls_maxiter = params["ls_maxiter"]
    max_step   = params["max_step"]
    tol        = params["tol"]
    vtol       = params["vtol"]
    verb       = params["verb"]
    monitor_rmse     = params.get("monitor_rmse", False)
    monitor_interval = params.get("monitor_interval", 1)

    # EIJ
    if "EIJ" in params:
        EIJ = params["EIJ"]
    else:
        eye = sparse.eye(n, format="csc")
        EIJ = eye[:, Is] - eye[:, Js]

    # initial cost
    Z = EIJ.T @ Y
    estimDists = np.sum(Z**2, axis=1)
    errors = estimDists - knownDists
    mean_knownDists = np.mean(knownDists**2)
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

    for it in range(1, maxiter + 1):
        S = sparse.diags(2.0 * errors / m)
        grad_Y = EIJ @ (S @ Z)
        gradientNorm = np.linalg.norm(grad_Y, "fro")**2
        infos["sqnormgrad"].append(gradientNorm)

        if it > 1:
            if s == 1:
                max_step = 2.0 * max_step
            elif s >= 3:
                max_step = 2.0 * stepSize

        Yt = Y.copy()
        stepSize = max_step

        for s in range(1, ls_maxiter + 1):
            Y = Yt - stepSize * grad_Y

            Z = EIJ.T @ Y
            estimDists = np.sum(Z**2, axis=1)
            errors = estimDists - knownDists
            newcost = np.mean(errors**2)

            armijo = (cost - newcost) >= sig_A * stepSize * gradientNorm
            if armijo:
                break
            else:
                stepSize /= 2.0

        if monitor_rmse and (it % monitor_interval == 0):
            current_rmse = RMSE(Y, trueDists)
            infos["rmse_time"].append(time.process_time() - time_init)
            infos["rmse"].append(current_rmse)

        infos["costs"][it] = newcost
        infos["time"].append(time.process_time() - time_init)
        infos["linesearch"].append(s)

        if verb:
            print(f"[{it:04d}] cost = {newcost:g}, grad norm = {gradientNorm:g}, "
                  f"#linesearch = {s:g}, step = {stepSize:g}")

        if newcost / mean_knownDists < tol or (cost - newcost) / cost < vtol:
            break

        cost = newcost

    infos["costs"] = infos["costs"][: it + 1]
    infos["iter"] = it

    if it >= maxiter and verb:
        print("Warning: maximum number of iterations has been reached.")

    return Y, infos
