import numpy as np
import pandas as pd
from fitting import fit
from simulation import generate_feedback, run_agent
from likelihood import generate_ratings  

# faixas da entrada 9 do limitations
RANGES = {
    "rho":     (1.0, 6.0),    # uniforme
    "lam":     (1.0, 6.0),    # uniforme
    "s2_d":    (0.25, 4.0),   # log-uniforme
    "sigma_r": (0.2, 1.0),    # uniforme
}

def draw_params(n, seed):
    """Sorteia n conjuntos de parâmetros verdadeiros.
    Devolve um DataFrame com n linhas e uma coluna por parâmetro."""
    rng = np.random.default_rng(seed)
    # TODO: rho, lam e sigma_r -> rng.uniform(baixo, alto, n)

    rho = rng.uniform(RANGES["rho"][0], RANGES["rho"][1], n)
    lam = rng.uniform(RANGES["lam"][0], RANGES["lam"][1], n)
    sigma_r = rng.uniform(RANGES["sigma_r"][0], RANGES["sigma_r"][1], n)    

    # TODO: s2_d -> log-uniforme

    s2_d= np.exp(rng.uniform(np.log(RANGES["s2_d"][0]), np.log(RANGES["s2_d"][1]), n))

    # TODO: juntar tudo num pd.DataFrame

    return pd.DataFrame({"rho": rho, "lam": lam, "s2_d": s2_d, "sigma_r": sigma_r})

UPPER = {"rho": 20, "lam": 20, "s2_d": 50, "sigma_r": None}

def make_bounds(free):
    """Upper bounds (natural scale, UPPER) converted to the u scale, in the order of free."""
    bounds = []
    for name in free:
        # TODO: se UPPER[name] for None  → (None, None)
        if UPPER[name] is None:
            bounds.append((None, None))

        # TODO: se name for "rho" ou "lam" → (None, np.log(UPPER[name] - 1))
        
        elif name in ("rho", "lam"):
            bounds.append((None, np.log(UPPER[name] - 1)))

        # TODO: se não (variâncias)         → (None, np.log(UPPER[name]))

        else:
            bounds.append((None, np.log(UPPER[name])))
    return bounds

    
AGENT_FIXED = {"s2_g": 1.0, "sigma2": 1.0, "m_g0": 0.0, "cov_update": "plain"}   # TODO: mesmos nomes e valores da Bia


def run_recovery(params, world_params, free, fixed, n_starts=10,
                 first_seed=2000, save_to=None):
    """Parameter recovery: simulate one participant per row of params, fit the full model with bounds.

    params       : DataFrame from draw_params, one row = true parameters of one participant
    world_params : the experiment (as in generate_feedback)
    free, fixed  : the model that is fitted
    first_seed   : participant i uses first_seed + i
    save_to      : path of a CSV file; results are saved after every participant

    Returns a DataFrame with one row per participant: true_*, est_*, nll, at_bound_*.
    """
    bounds = make_bounds(free)
    rows = []
    for i, row_params in params.iterrows():
        seed = first_seed + i

        # 1. the true parameters of THIS participant = fixed part + this row
        true = {**AGENT_FIXED, **row_params.to_dict()}

        # 2. simulate (same three lines as in model_recovery)
        # TODO: fb, ids = ...

        fb,ids= generate_feedback(world_params, seed=seed)

        # TODO: preds = ...

        df = run_agent(true, fb, ids) 
        predictions = df["prediction"].to_numpy()

        # TODO: ratings = ...

        ratings = generate_ratings(predictions, true["sigma_r"], seed=seed)

        # 3. fit the full model with bounds
        # TODO: est, nll = fit(..., bounds=bounds)

        est, nll = fit(feedback=fb, ratings=ratings, task_ids=ids,
               free=free, fixed=fixed, n_starts=n_starts, bounds=bounds)

        # 4. save true and estimated values
        row = {"seed": seed, "nll": nll}
        for p in free:
            row[f"true_{p}"] = true[p]
            # TODO: row[f"est_{p}"] = ...
            row[f"est_{p}"] = est[p]

        # 5. did the fit stop at a bound?
        for p in ["rho", "lam", "s2_d"]:
            # TODO: row[f"at_bound_{p}"] = est[p] >= 0.99 * UPPER[p]

            row[f"at_bound_{p}"] = est[p] >= 0.99 * UPPER[p]
            

        rows.append(row)
        print(f"participant {i + 1}/{len(params)} done")
        if save_to is not None:
            pd.DataFrame(rows).to_csv(save_to, index=False)

    return pd.DataFrame(rows)