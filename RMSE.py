import numpy as np
from scipy.spatial.distance import pdist

def RMSE(Y, trueDists):
    """
    Normalized root mean squared error between pairwise distances
    between rows of Y and ground‑truth squared distances trueDists.
    """
    dists = pdist(Y)          # 1D array of pairwise Euclidean distances
    mse = np.mean((np.sqrt(trueDists) - dists)**2) / np.mean(trueDists)
    return np.sqrt(mse)
