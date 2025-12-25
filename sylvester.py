import numpy as np

def sylvester(sym_mat, asym_mat):
    """
    Solve Omega * sym_mat + sym_mat * Omega = asym_mat
    for Omega, assuming sym_mat is symmetric and asym_mat is skew-symmetric.

    Python version of sylvester.m
    """
    p = sym_mat.shape[1]
    # eigendecomposition S = V D V^T
    D, V = np.linalg.eigh(sym_mat)  # symmetric, so eigh is лучше

    O = np.zeros((p, p), dtype=sym_mat.dtype)
    O2 = V.T @ asym_mat @ V

    for i in range(p - 1):
        for j in range(i + 1, p):
            A = D[i] + D[j]
            if A != 0:
                O[i, j] = O2[i, j] / A
            else:
                O[i, j] = 0.0

    O = O - O.T
    omega = V @ O @ V.T
    return omega
