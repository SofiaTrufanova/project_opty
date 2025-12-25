def DefaultParams(params=None):
    """
    Set default parameters for gradient descent and trust-region algorithms.
    Python version of DefaultParams.m

    Parameters
    ----------
    params : dict or None

    Returns
    -------
    params : dict with default fields filled in
    """
    if params is None:
        params = {}

    # Tolerance on absolute value
    params.setdefault("tol", 1e-5)

    # Tolerance on relative value
    params.setdefault("vtol", 1e-5)

    # Tolerance on smallest eigenvalue of Sy
    params.setdefault("smin_tol", 1e-3)

    # Tolerance on smallest singular value of Y
    params.setdefault("vp_tol", 1e-3)

    # Verbosity
    params.setdefault("verb", True)

    # Maximum step size during line-search
    params.setdefault("max_step", 10.0)

    # Armijo parameter
    params.setdefault("sig_A", 0.5)

    # Max number of line-search steps
    params.setdefault("ls_maxiter", 100)

    # Max number of iterations
    params.setdefault("maxiter", 10000)

    # Max number of TR iterations
    params.setdefault("maxiter_tr", 1000)

    # Quartic kernel parameters
    params.setdefault("alpha", 1.0)
    params.setdefault("beta", 1.0)
    params.setdefault("sigma", 1.0)

    # Gram-kernel inner loop
    params.setdefault("gram_inner_tol", 1e-3)
    params.setdefault("gram_max_iter", 50)

    return params
