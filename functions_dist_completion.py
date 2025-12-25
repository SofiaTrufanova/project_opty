from scipy import sparse
import numpy as np

def functions_dist_completion(tag, x, eta, param_tr):
    """
    tag: 'f' | 'grad_f' | 'hessian'
    x   : (n, p)
    eta : (n, p) for 'hessian', иначе None
    param_tr: [Is, Js, trueDists, EIJ]
    """
    trueDists = param_tr[2]
    EIJ = param_tr[3]
    m = len(trueDists)

    if tag == 'f':
        xij = EIJ.T @ x
        estimDists = np.sum(xij**2, axis=1)
        return 0.5 * np.mean((estimDists - trueDists)**2)

    elif tag == 'grad_f':
        xij = EIJ.T @ x
        estimDists = np.sum(xij**2, axis=1)
        S = sparse.diags(2.0 * (estimDists - trueDists) / m)
        return EIJ @ (S @ xij)

    elif tag == 'hessian':
        zij = EIJ.T @ eta
        xij = EIJ.T @ x
        estimDists = np.sum(xij**2, axis=1)
        crossYZ = 2.0 * np.sum(xij * zij, axis=1)

        S1 = sparse.diags(2.0 * (estimDists - trueDists) / m)
        S2 = sparse.diags(2.0 * crossYZ / m)

        term1 = EIJ @ (S1 @ zij)
        term2 = EIJ @ (S2 @ xij)
        return term1 + term2

    else:
        raise ValueError(f"Unknown tag {tag}")
