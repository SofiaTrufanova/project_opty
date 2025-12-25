import numpy as np
from h_kernel import *
from grad_h import *


def Dh(X, Y, alpha, beta, sigma):
    """
    Bregman distance of the Gram quartic kernel between matrices X and Y.

    output = h(X) - h(Y) - <grad_h(Y), X - Y>
    """
    hX = h_kernel(X, alpha, beta, sigma)
    hY = h_kernel(Y, alpha, beta, sigma)
    grad_h_Y = grad_h(Y, alpha, beta, sigma)
    return hX - hY - np.sum(grad_h_Y * (X - Y))
