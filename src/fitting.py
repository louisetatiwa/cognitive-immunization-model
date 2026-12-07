import numpy as np
from likelihood import neg_log_likelihood
from scipy.optimize import minimize

def unpack(u, free, fixed):
    """Turn the optimizer's vector u into a parameter dictionary.

    u     : array with one number per free parameter, in the order of `free`
    free  : list of names of the fitted parameters, e.g. ["s2_d", "sigma_r", "rho", "lam"]
    fixed : dict with the parameters that are not fitted
    """
    params = {}
    for name, value in zip(free, u):
        if name in ("rho", "lam"):
            params[name] = np.exp(value) + 1     # >= 1
        else:
            params[name] = np.exp(value)         # > 0 (variances, sigma_r)
    return {**fixed, **params}


def objective(u, free, fixed, feedback, ratings, task_ids):
    """Negative log-likelihood as a function of the unbounded vector u (what the optimizer sees)."""
    params = unpack(u, free, fixed)
    return neg_log_likelihood(params, feedback, ratings, task_ids)


def fit(feedback, ratings, task_ids, free, fixed, n_starts=10, seed=0):
    """Maximum likelihood fit from several random starting points.

    Returns the best parameters (natural scale) and the minimized -log L.
    """
    fixed = {**fixed, "m_g0": ratings[0]}     # m_g0 fixed to the first rating
    rng = np.random.default_rng(seed)
    best = None

    for i in range(n_starts):
        u0 = rng.normal(0.0, 1.0, size=len(free))     # one random start per free parameter
        res = minimize(objective, u0,
                       args=(free, fixed, feedback, ratings, task_ids),
                       method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res

    return unpack(best.x, free, fixed), best.fun