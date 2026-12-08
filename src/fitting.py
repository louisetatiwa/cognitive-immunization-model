import numpy as np
import pandas as pd
from scipy.optimize import minimize
from simulation import generate_feedback, run_agent
from likelihood import generate_ratings, neg_log_likelihood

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


def fit(feedback, ratings, task_ids, free, fixed, n_starts=10, seed=0, bounds= None):
    """Maximum likelihood fit from several random starting points.

    Returns the best parameters (natural scale) and the minimized -log L.

    what are the bounds?
    """
    fixed = {**fixed, "m_g0": ratings[0]}     # m_g0 fixed to the first rating
    rng = np.random.default_rng(seed)
    best = None

    for i in range(n_starts):
        u0 = rng.normal(0.0, 1.0, size=len(free))  
        if bounds is not None:
            # TODO: fazer duas listas a partir de bounds:
            #       lows  = o primeiro número de cada par (None vira -np.inf)

            lows= [-np.inf if lo is None else lo for (lo,hi) in bounds]

            #       highs = o segundo número de cada par  (None vira  np.inf)

            highs = [np.inf if hi is None else hi for (lo, hi) in bounds]

            # TODO: u0 = np.clip(u0, lows, highs)   # one random start per free parameter

            u0 = np.clip(u0, lows, highs) 

        res = minimize(objective, u0,
                       args=(free, fixed, feedback, ratings, task_ids),
                       method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res

    return unpack(best.x, free, fixed), best.fun

def bic(nll, k, n):
    """Bayesian information criterion: 2 * (-log L) + k * ln(n). Lower is better."""
    return 2 * nll + k * np.log(n)

def model_recovery(true_params, world_params, models, n_participants,
                   first_seed=0, n_starts=10, save_to=None):
    """Simulate participants from one agent and fit every candidate model to each of them.

    true_params    : parameters of the agent that generates the data
    world_params   : the experiment (as in generate_feedback)
    models         : dict  name -> (free, fixed), the candidate models to fit
    n_participants : how many simulated participants
    first_seed     : seed of the first participant (participant i uses first_seed + i)
    save_to        : path of a CSV file; results are saved after every participant

    Returns a DataFrame with one row per participant: -log L, BIC and estimates of every model.
    """
    rows = []
    for i in range(n_participants):
        seed = first_seed + i

        # 1. simulate one participant: new feedback sequence, predictions, noisy ratings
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

        # 3. progress, and save so far (nothing is lost if something stops)
        print(f"participant {i + 1}/{n_participants} done")
        if save_to is not None:
            pd.DataFrame(rows).to_csv(save_to, index=False)

    return pd.DataFrame(rows)