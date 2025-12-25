import numpy as np

def grad_h(X, alpha, beta, sigma):
    """
    Gradient of the Gram quartic kernel with coefficients alpha, beta, sigma.

    Parameters
    ----------
    X : ndarray, shape (n, r)
    alpha, beta, sigma : floats

    Returns
    -------
    output : ndarray, same shape as X
    """
    n = np.linalg.norm(X, 'fro')**2
    output = (alpha * n + sigma) * X

    if sigma > 0.0:
        output = output + beta * X @ (X.T @ X)

    return output
