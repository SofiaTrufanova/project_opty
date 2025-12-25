import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh  # аналог eigs('SA')
from DefaultParams import *


def lowrank_dist_completion(algofun, Is, Js, knownDists, Y, params):
    """
    Python version of lowrank_dist_completion.m

    Parameters
    ----------
    algofun : callable
        Optimization routine: (Is, Js, knownDists, Y, params) -> (Y, infos_algo)
        e.g. gd_dist_completion or tr_dist_completion.
    Is, Js : 1D int arrays
        Indices (0-based) of point pairs.
    knownDists : 1D float array
        Observed squared distances.
    Y : 2D float array, shape (n, p0)
        Initial factor matrix of rank p0.
    params : dict
        Algorithm parameters (will be completed by DefaultParams).

    Returns
    -------
    Y : 2D array
        Final factor matrix (n x r).
    infos : dict
        'costs'    : concatenated cost trajectories for all ranks,
        'newRank'  : cumulative iteration indices where rank was increased.
    """

    params = DefaultParams(params)

    verb      = params["verb"]
    sig_A     = params["sig_A"]
    max_step  = params["max_step"]
    ls_maxiter = params["ls_maxiter"]
    smin_tol  = params["smin_tol"]
    vp_tol    = params["vp_tol"]

    n, p0 = Y.shape
    m = len(knownDists)

    pmax = params.get("pmax", n)

    # EIJ: n x m, столбцы e_i - e_j
    eye = sparse.eye(n, format="csc")
    EIJ = eye[:, Is] - eye[:, Js]
    params["EIJ"] = EIJ     # чтобы внутренние алгоритмы не пересчитывали

    infos = {
        "costs": np.array([], dtype=float),
        "newRank": np.array([], dtype=int),
    }

    # для eigsh
    opts_maxiter = None  # можно задать при желании

    print(f">> Inner algorithm is {algofun.__name__} <<")

    p = p0
    restartDir = None

    while p <= pmax:
        print(f">> Rank {p} <<")

        if p > p0:
            if restartDir is None:
                print("No restart dir available, random restart is performed")
                Y = np.random.randn(n, p)
            else:
                print(">> Line-search with restart direction")
                # добавляем нулевой столбец
                Y = np.column_stack([Y[:, :p-1], np.zeros(n)])
                # старая стоимость
                Z = Y[Is, :] - Y[Js, :]
                estimDists = np.sum(Z**2, axis=1)
                errors = estimDists - knownDists
                costBefore = 0.5 * np.mean(errors**2)
                print(f">> Cost before = {costBefore:f}")

                # очень грубая оценка шага
                stepsize = 4.0 * (n**2) / ((1 + 2*np.sqrt(n)) * m) * max_step

                for i in range(ls_maxiter):
                    Y[:, p-1] = stepsize * restartDir

                    Z = Y[Is, :] - Y[Js, :]
                    estimDists = np.sum(Z**2, axis=1)
                    errors = estimDists - knownDists
                    costAfter = 0.5 * np.mean(errors**2)
                    print(f">> Cost after = {costAfter:f}")

                    # условие монотонности (Armijo для s_min)
                    # здесь предполагаем, что s_min уже посчитан на прошлом шаге
                    armijo = (costAfter - costBefore) <= -sig_A * stepsize**2 * abs(s_min)
                    if armijo:
                        break
                    else:
                        stepsize /= 2.0

                if (costAfter >= costBefore) or abs(costAfter - costBefore) < 1e-8:
                    print("Decrease is not sufficient, random restart")
                    Y = np.random.randn(n, p)

        # запуск внутреннего алгоритма при текущем ранге p
        Y, infos_algo = algofun(Is, Js, knownDists, Y, params)

        infos["costs"] = np.concatenate([infos["costs"], infos_algo["costs"]])
        # infos_algo["iter"] — число итераций на этом ранге
        infos["newRank"] = np.concatenate(
            [infos["newRank"], np.array([infos_algo["iter"]], dtype=int)]
        )

        # градиент по X = YY^T в терминах расстояний
        Z = Y[Is, :] - Y[Js, :]
        estimDists = np.sum(Z**2, axis=1)
        errors = estimDists - knownDists

        # dual variable Sy
        S_diag = 2.0 * errors / m
        S = sparse.diags(S_diag)
        Sy = 0.5 * EIJ @ (S @ EIJ.T)     # n x n, sparse

        # наименьшее алгебраическое собственное значение и вектор
        # 'SA' ~ smallest algebraic
        s_min, v = eigsh(Sy, k=1, which='SA', maxiter=opts_maxiter)
        s_min = float(s_min[0])
        v = v[:, 0]

        # проверка вырожденности Y
        vp = np.linalg.svd(Y, compute_uv=False)

        print(f">> smin = {s_min:f}, and min(vp) = {vp.min():f}")

        # критерий останова по теореме (Journee/Mishra)
        if (s_min > -smin_tol) or (vp.min() < vp_tol):
            break

        p += 1

        if s_min < -1e-10:
            restartDir = v
        else:
            restartDir = None
        # Sy и v больше не нужны
        del Sy, v

    # превращаем newRank в кумулятивную сумму, как в MATLAB
    if infos["newRank"].size > 0:
        infos["newRank"] = np.cumsum(infos["newRank"])

    return Y, infos
