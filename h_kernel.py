import numpy as np

def h_kernel(X, alpha, beta, sigma):
    """
    Value of the quartic kernel with coefficients alpha, beta, sigma
    applied to matrix X.
    """
    nX = np.linalg.norm(X, 'fro')**2
    output = 0.25 * alpha * nX**2 + 0.5 * sigma * nX

    if beta > 0.0:
        output += 0.25 * beta * np.linalg.norm(X.T @ X, 'fro')**2

    return output
