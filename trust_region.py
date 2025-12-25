import numpy as np
import time
from RMSE import *


def trust_region(fun_set, fun_obj, x0, param_tr,
                 user_tol, user_vtol, maxiter_tr, verb, trueDists):
    """
    Python version of trust_region.m (Riemannian TR on manifolds).

    fun_set: callable(tag, x, fun_obj, param_tr) -> ...
      'f', 'grad_f', 'retraction', 'hessian', 'metric', 'project'
    fun_obj: объект с данными задачи (у Mishra это структура с функциями)
    x0: начальная точка (матрица Y)
    param_tr: список дополнительных параметров [Is, Js, knownDists, EIJ]
    user_tol, user_vtol: допуски
    maxiter_tr: макс. число внешних итераций
    verb: печать логов
    trueDists: вектор истинных квадратов расстояний (для RMSE)
    """

    # ----- параметры по умолчанию -----
    p = x0.shape[1]
    Delta_bar = 10 * p
    Delta0 = p
    min_inner = 0
    max_inner = np.iinfo(np.int64).max
    min_outer = 3
    max_outer = maxiter_tr
    epsilon = user_tol
    vepsilon = user_vtol
    kappa = 0.1
    theta = 1.0
    rho_prime = 0.1
    useRand = 0
    debug = 0

    # ----- инициализация -----
    k = 0
    stop_outer = False

    x = x0
    fx = fun_set('f', x, fun_obj, param_tr)
    fgradx = fun_set('grad_f', x, fun_obj, param_tr)

    Delta = Delta0

    costs = np.zeros(max_outer + 1)
    costs[0] = fx

    rmse_vals = [RMSE(x, trueDists)]
    times = [0.0]
    time_init = time.process_time()

    if verb:
        print(f"[{0:04d}] cost = {costs[0]:g}")

    # ===== основной TR‑цикл =====
    while not stop_outer:
        k += 1
        fx_old = fx

        # стартовое eta
        eta = np.zeros_like(fgradx)

        # решаем TR‑подзадачу усечённым CG
        eta, numit, stop_inner = tCG(
            fun_set, x, fgradx, eta, Delta, theta, kappa,
            min_inner, max_inner, useRand, debug, fun_obj, param_tr
        )

        # ретракция
        x_prop = fun_set('retraction', x, eta, fun_obj, param_tr)

        # значение функции в предложенной точке
        fx_prop = fun_set('f', x_prop, fun_obj, param_tr)

        # Гессиан вдоль eta
        Heta = fun_set('hessian', x, eta, fun_obj, param_tr)

        rhonum = fx - fx_prop
        rhoden = -fun_set('metric', x, fgradx, eta, fun_obj, param_tr) \
                 - 0.5 * fun_set('metric', x, Heta, eta, fun_obj, param_tr)
        rho = rhonum / rhoden

        # обновление радиуса
        if rho < 0.25:
            Delta = 0.25 * Delta
        elif rho > 0.75 and (stop_inner == 2 or stop_inner == 1):
            Delta = min(2.0 * Delta, Delta_bar)

        # приём / отклонение шага
        if rho > rho_prime:
            accept = True
            x = x_prop
            fx = fx_prop
            fgradx = fun_set('grad_f', x, fun_obj, param_tr)
            norm_grad = np.sqrt(fun_set('metric', x, fgradx, fgradx, fun_obj, param_tr))
        else:
            accept = False

        # критерий останова
        if accept and k > min_outer and (
            abs(rhonum) < epsilon or abs(rhonum) / fx_old < vepsilon
        ):
            stop_outer = True

        if k >= max_outer:
            if verb:
                print(f"Maximum number of iterations ({k}) is reached")
            stop_outer = True

        costs[k] = fx
        rmse_vals.append(RMSE(x, trueDists))
        times.append(time.process_time() - time_init)

        if verb:
            print(f"[{k:04d}] cost = {costs[k]:g} - radius = {Delta:g}")

    return x, fx, costs[: k + 1], np.array(times), np.array(rmse_vals)


def tCG(fun_set, x, grad, eta, Delta, theta, kappa,
        min_inner, max_inner, useRand, debug, fun_obj, param_tr):
    """
    Python version of tCG (truncated Steihaug–Toint CG) from trust_region.m.
    """

    eta = np.zeros_like(grad)
    r = grad.copy()
    e_Pe = 0.0

    r_r = fun_set('metric', x, r, r, fun_obj, param_tr)
    norm_r = np.sqrt(r_r)
    norm_r0 = norm_r
    z = r.copy()
    z_r = r_r
    d_Pd = z_r

    delta = -z
    e_Pd = 0.0

    stop_tCG = 5
    j = 0

    for j in range(1, max_inner + 1):
        Hxd = fun_set('hessian', x, delta, fun_obj, param_tr)
        d_Hd = fun_set('metric', x, delta, Hxd, fun_obj, param_tr)

        alpha = z_r / d_Hd
        e_Pe_new = e_Pe + 2.0 * alpha * e_Pd + alpha * alpha * d_Pd

        if d_Hd <= 0 or e_Pe_new >= Delta**2:
            tau = (-e_Pd + np.sqrt(e_Pd * e_Pd + d_Pd * (Delta**2 - e_Pe))) / d_Pd
            eta = eta + tau * delta
            if d_Hd <= 0:
                stop_tCG = 1
            else:
                stop_tCG = 2
            break

        e_Pe = e_Pe_new
        eta = eta + alpha * delta

        r = r + alpha * Hxd
        r = fun_set('project', x, r, fun_obj, param_tr)

        r_r = fun_set('metric', x, r, r, fun_obj, param_tr)
        norm_r = np.sqrt(r_r)

        if j >= min_inner and norm_r <= norm_r0 * min(norm_r0**theta, kappa):
            if kappa < norm_r0**theta:
                stop_tCG = 3
            else:
                stop_tCG = 4
            break

        z = r.copy()
        zold_rold = z_r
        z_r = r_r
        beta = z_r / zold_rold
        delta = -z + beta * delta

        e_Pd = beta * (e_Pd + alpha * d_Pd)
        d_Pd = z_r + beta * beta * d_Pd

    inner_it = j
    return eta, inner_it, stop_tCG
