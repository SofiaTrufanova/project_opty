import numpy as np
from scipy import sparse
from functions_dist_completion import *
from functions_manifold import *
from trust_region import *
from DefaultParams import *


def tr_dist_completion(Is, Js, knownDists, Y, trueDists, params):
    params = DefaultParams(params)

    # param_tr = {Is, Js, knownDists, EIJ}
    n = Y.shape[0]
    eye = sparse.eye(n, format="csc")
    EIJ = eye[:, Is] - eye[:, Js]
    param_tr = [Is, Js, knownDists, EIJ]

    Y_final, f, costs, times, rmses = trust_region(
        functions_manifold,
        functions_dist_completion,
        Y,
        param_tr,
        params["tol"],
        params["vtol"],
        params["maxiter_tr"],
        params["verb"],
        trueDists,
    )

    infos = {
        "costs": costs,
        "time": times,
        "rmse": rmses,
        "iter": len(costs) - 1,
        "rmse_time": times,
    }
    return Y_final, infos
