import numpy as np
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
from tr_dist_completion import *
from bg_dist_completion import *
from gd_dist_completion import *

# ======== GENERATING THE PROBLEM ========

n = 5000
r = 3

n_runs = 1

fractionOfUnknown = 0.95
p = 1.0 - fractionOfUnknown

# Helix data
To = 2 * np.pi * np.random.rand(n, 1)
Yo = np.zeros((n, r))
Yo[:, 0] = np.cos(3.0 * To[:, 0])
Yo[:, 1] = np.sin(3.0 * To[:, 0])
Yo[:, 2] = 2.0 * To[:, 0]

Yo = Yo / np.linalg.norm(Yo, 'fro')

# true squared distances
trueDists = pdist(Yo)**2

# train / test split of distances
test = np.zeros_like(trueDists, dtype=bool)
k = int(np.floor(len(trueDists) * fractionOfUnknown))
test[:k] = True
np.random.shuffle(test)
train = ~test
m = np.sum(train)

# ======= ALGORITHM PARAMETERS =======

params = {}
params["maxiter"] = 1000
params["pmax"] = r
params["tol"] = 1e-28
params["vtol"] = 1e-28
params["verb"] = True

params["gram_inner_tol"] = 1e-7
params["gram_max_iter"] = 50
params["max_step"] = 1.0
params["ls_maxiter"] = 20

params["maxiter_tr"] = 50
params["monitor_rmse"] = True
params["monitor_interval"] = 20

# Compute all pair indices (i<j) in MATLAB‑порядке
H = np.tril(np.ones((n, n), dtype=bool), k=-1)
I, J = np.where(H)    # 0-based indices

# Параметры NoLips (в MATLAB цель делилась на m, поэтому масштабируем так же)
quartic_param = 9.0 * n * p / m
quad_param = 2.0 * np.linalg.norm(trueDists[train]) / m
params["alpha"] = 2.0 * quartic_param
params["beta"] = quartic_param
params["sigma"] = quad_param

# ==== DOING SEVERAL RUNS =====

time_values = [None] * 4
rmse_values = [None] * 4
all_infos = [[None] * 4 for _ in range(n_runs)]

for run in range(n_runs):
    # initial condition
    Y0 = np.random.randn(n, r)
    m = np.sum(train)

    # Norm kernel
    params["alpha"] = 6.0 * quartic_param
    params["beta"] = 0.0
    Y_bg, infos_bg = bg_dist_completion(
        I[train], J[train], trueDists[train], Y0, trueDists, params
    )
    all_infos[run][0] = infos_bg

    # Gram kernel
    params["beta"] = quartic_param
    params["alpha"] = quartic_param
    Y_bg2, infos_bg2 = bg_dist_completion(
        I[train], J[train], trueDists[train], Y0, trueDists, params
    )
    all_infos[run][1] = infos_bg2

    # Gradient descent
    Y_gd, infos_gd = gd_dist_completion(
        I[train], J[train], trueDists[train], Y0, trueDists, params
    )
    all_infos[run][2] = infos_gd

    # Trust-region
    params["tol"] = 1e-15
    Y_tr, infos_tr = tr_dist_completion(
        I[train], J[train], trueDists[train], Y0, trueDists, params
    )
    all_infos[run][3] = infos_tr

# ====== Averaging over runs ======

time_values = [None] * 4
rmse_values = [None] * 4

for algo in range(4):
    time_values[algo] = np.array(all_infos[0][algo]["rmse_time"], dtype=float)
    rmse_values[algo] = np.array(all_infos[0][algo]["rmse"], dtype=float)

    for run in range(1, n_runs):
        t_new = np.array(all_infos[run][algo]["rmse_time"], dtype=float)
        r_new = np.array(all_infos[run][algo]["rmse"], dtype=float)

        n_meas_old = time_values[algo].shape[0]
        n_meas_new = min(n_meas_old, t_new.shape[0])

        time_values[algo] = time_values[algo][:n_meas_new] + t_new[:n_meas_new]
        rmse_values[algo] = rmse_values[algo][:n_meas_new] + r_new[:n_meas_new]

    time_values[algo] /= n_runs
    rmse_values[algo] /= n_runs

# ====== Plotting ======

plt.figure(figsize=(4, 4))
linestyles = ['r-', 'r-.', 'r--', 'r-x']  # можно адаптировать под matplotlib

for algo in range(4):
    plt.semilogy(time_values[algo], rmse_values[algo],
                 linestyles[algo], linewidth=1.8, markersize=8)

plt.legend(['Dyn-NoLips', 'Dyn-NoLips-Gram', 'GD + Armijo', 'Trust region'])
plt.xlabel('CPU Time (s)')
plt.ylabel('RMSE')
plt.grid(True, which="both", ls=":")
plt.tight_layout()
plt.show()
