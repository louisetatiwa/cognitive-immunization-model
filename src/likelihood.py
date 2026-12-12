import numpy as np
from simulation import run_agent


def generate_ratings(predictions, sigma_r, seed):
    """Simulated ratings: the agent's predictions plus Gaussian response noise (SD sigma_r).

    The seed [seed, 1] gives a random stream different from generate_feedback(seed),
    so response noise and feedback noise are independent.
    """
    rng = np.random.default_rng([seed, 1])
    noise = rng.normal(loc=0.0, scale=sigma_r, size=len(predictions))
    return predictions + noise


def neg_log_likelihood(params, feedback, ratings, task_ids):
    """−log L of the ratings, given the agent's parameters and the feedback it received.

    Runs the agent on the feedback, takes its prediction on every trial (and on C),
    and scores the ratings with Gaussian response noise sigma_r:
    −log L = (T/2)·log(2π·sigma_r²) + Σ (rating − prediction)² / (2·sigma_r²)
    """
    predictions = run_agent(params, feedback, task_ids)["prediction"].to_numpy()
    T = len(ratings)
    sigma_r = params["sigma_r"]
    first = (T / 2) * np.log(2 * np.pi * sigma_r**2)
    second = np.sum((ratings - predictions) ** 2) / (2 * sigma_r**2)
    return first + second
