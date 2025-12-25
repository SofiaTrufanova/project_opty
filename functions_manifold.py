import numpy as np
from scipy.linalg import solve_sylvester
from scipy.sparse.linalg import eigsh

def functions_manifold(tag, x, *args):
    """
    Python version of functions_manifold.m

    tags and expected args:
      'metric'    : (eta, zeta, fun_obj, param_tr)
      'project'   : (eta, fun_obj, param_tr)
      'retraction': (eta, fun_obj, param_tr)
      'f'         : (fun_obj, param_tr)
      'grad_f'    : (fun_obj, param_tr)
      'hessian'   : (eta, fun_obj, param_tr)
    """
    if tag == 'metric':
        eta, zeta = args[0], args[1]
        return float(np.trace(eta.T @ zeta))

    elif tag == 'project':
        eta = args[0]
        SS = x.T @ x
        mat = x.T @ eta
        AS = mat - mat.T
        O = solve_sylvester(SS, SS, AS)
        return eta - x @ O

    elif tag == 'retraction':
        eta = args[0]
        return x + eta

    elif tag == 'f':
        fun_obj, param_tr = args[0], args[1]
        return fun_obj('f', x, None, param_tr)

    elif tag == 'grad_f':
        fun_obj, param_tr = args[0], args[1]
        return fun_obj('grad_f', x, None, param_tr)

    elif tag == 'hessian':
        eta, fun_obj, param_tr = args[0], args[1], args[2]
        hess = fun_obj('hessian', x, eta, param_tr)
        return functions_manifold('project', x, hess, None, param_tr)

    else:
        raise ValueError(f"Unknown tag {tag}")
