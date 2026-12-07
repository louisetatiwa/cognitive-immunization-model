import numpy as np
from likelihood import neg_log_likelihood
from scipy.optimize import minimize

def unpack(u, fixed):
    """Turn the optimizer's vector u into a parameter dictionary.

    u     : array of 5 numbers, order: s2_g, s2_d, sigma_r, rho, lam
    fixed : dict with the parameters that are not fitted (m_g0, sigma2, cov_update)
    """
    params = {
        "s2_g":    np.exp(u[0]),
        "s2_d":   np.exp(u[1]),
        "sigma_r": np.exp(u[2]),
        "rho":     np.exp(u[3])+1,
        "lam":     np.exp(u[4])+1,
    }
    return {**fixed, **params}

def objective(u, fixed, feedback, ratings, task_ids):
    """Negative log-likelihood as a function of the unbounded vector u (what the optimizer sees)."""

    params = unpack(u,fixed)                      # 1. turn u into a dictionary


    return neg_log_likelihood(params,feedback,ratings,task_ids)                    # 2. score the ratings with those parameters

def fit(feedback, ratings, task_ids, fixed, n_starts=10, seed=0):
    """Maximum likelihood fit from several random starting points.

    Returns the best parameters (natural scale) and the minimized -log L.
    """
    fixed = {**fixed, "m_g0": ratings[0]}     # m_g0 fixed to the first rating
    rng = np.random.default_rng(seed)
    best = None

    for i in range(n_starts):
        u0 = rng.normal(0.0, 1.0, size=5)     # random starting point
        res = minimize(objective, u0,
                       args=(fixed, feedback, ratings, task_ids),
                       method="L-BFGS-B")
        if best is None or res.fun< best.fun:                             # first run, or better than the best so far
            best = res

    return unpack(best.x, fixed), best.fun