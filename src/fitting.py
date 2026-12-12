import numpy as np
import pandas as pd
from scipy.optimize import minimize
from simulation import generate_feedback, run_agent
from likelihood import generate_ratings, neg_log_likelihood


def unpack(u, free, fixed):
    """Turn the optimizer's unbounded vector u into a parameter dictionary.

    rho and lam = exp(u) + 1 (always > 1); variances and sigma_r = exp(u) (always > 0).
    free  : names of the fitted parameters, in the order of u
    fixed : parameters that are not fitted
    """
    params = {}
    for name, value in zip(free, u):
        if name in ("rho", "lam"):
            params[name] = np.exp(value) + 1
        else:
            params[name] = np.exp(value)
    return {**fixed, **params}


def objective(u, free, fixed, feedback, ratings, task_ids):
    """−log L as a function of the unbounded vector u (what the optimizer sees)."""
    params = unpack(u, free, fixed)
    return neg_log_likelihood(params, feedback, ratings, task_ids)


def fit(feedback, ratings, task_ids, free, fixed, n_starts=10, seed=0, bounds=None):
    """Maximum likelihood fit (L-BFGS-B) from several random starting points.

    m_g0 is fixed to the first rating. bounds: optional list of (low, high) per free
    parameter, on the transformed scale u (None = no bound); random starts are clipped
    to the bounds. Returns the best parameters (natural scale) and the minimized −log L.
    """
    fixed = {**fixed, "m_g0": ratings[0]}
    rng = np.random.default_rng(seed)
    best = None

    for _ in range(n_starts):
        u0 = rng.normal(0.0, 1.0, size=len(free))
        if bounds is not None:
            lows = [-np.inf if lo is None else lo for (lo, hi) in bounds]
            highs = [np.inf if hi is None else hi for (lo, hi) in bounds]
            u0 = np.clip(u0, lows, highs)
        res = minimize(objective, u0,
                       args=(free, fixed, feedback, ratings, task_ids),
                       method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res

    return unpack(best.x, free, fixed), best.fun


def bic(nll, k, n):
    """Bayesian information criterion: 2·(−log L) + k·ln(n). Lower is better."""
    return 2 * nll + k * np.log(n)


def model_recovery(true_params, world_params, models, n_participants,
                   first_seed=0, n_starts=10, save_to=None):
    """Simulate participants from one agent and fit every candidate model to each of them.

    models : dict name -> (free, fixed). Participant i uses seed first_seed + i.
    save_to: optional CSV path; results are saved after every participant.
    Returns one row per participant: −log L, BIC and estimates of every model.
    """
    rows = []
    for i in range(n_participants):
        seed = first_seed + i

        # 1. simulate one participant: feedback, predictions, noisy ratings
        fb, ids = generate_feedback(world_params, seed)
        preds = run_agent(true_params, fb, ids)["prediction"].to_numpy()
        ratings = generate_ratings(preds, true_params["sigma_r"], seed)

        # 2. fit every candidate model to this participant
        row = {"seed": seed}
        for name, (free, fixed) in models.items():
            est, nll = fit(ratings=ratings, feedback=fb, task_ids=ids,
                           free=free, fixed=fixed, n_starts=n_starts)
            row[f"nll_{name}"] = nll
            row[f"bic_{name}"] = bic(nll, len(free), len(ratings))
            for p in free:
                row[f"{p}_{name}"] = est[p]
        rows.append(row)

        # 3. progress, and save so far
        print(f"participant {i + 1}/{n_participants} done")
        if save_to is not None:
            pd.DataFrame(rows).to_csv(save_to, index=False)

    return pd.DataFrame(rows)