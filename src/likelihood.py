import numpy as np
import pandas as pd
from simulation import generate_feedback, run_agent, simulate
from scipy.stats import norm

def generate_ratings(predictions,sigma_r,seed):
    rng = np.random.default_rng([seed, 1])
    noise = rng.normal(loc=0.0, scale=sigma_r, size=len(predictions))
    ratings= predictions + noise
    return ratings


def neg_log_likelihood(params, feedback, ratings, task_ids):
    # 1. run the agent on the participant's feedback and get its predictions
    df= run_agent(params,feedback,task_ids)
    predictions= []
    for i in range(len(df)):
        predictions.append(df.loc[i,'prediction'])
    # 2. T = number of ratings, sigma_r from params
    T= len(ratings)
    # 3. first term:  (T/2) * log(2 * pi * sigma_r^2)
    first= (T/2) * np.log(2 * np.pi * params['sigma_r']**2)
    # 4. second term: sum of squared errors / (2 * sigma_r^2)
    second= np.sum((ratings - predictions)**2) / (2 * params['sigma_r']**2)
    # 5. return first term + second term
    return first + second

def test_ratings_reproducible_and_noisy():
    preds = np.zeros(26)
    r1 = generate_ratings(preds, sigma_r=0.5, seed=1)
    r2 = generate_ratings(preds, sigma_r=0.5, seed=1)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1, preds)

def test_nll_matches_formula():
    fb, ids = generate_feedback(world_params, seed=1)
    params = {**healthy, "sigma_r": 0.5}
    preds = run_agent(params, fb, ids)["prediction"].to_numpy()
    ratings = generate_ratings(preds, 0.5, seed=1)
    by_hand = 0.5 * len(ratings) * np.log(2 * np.pi * 0.5**2) + np.sum((ratings - preds) ** 2) / (2 * 0.5**2)
    assert np.isclose(neg_log_likelihood(params, fb, ratings, ids), by_hand)

def test_true_params_fit_better_than_wrong_ones():
    fb, ids = generate_feedback(world_params, seed=1)
    true = {**healthy, "rho": 4.0, "sigma_r": 0.3}
    ratings = generate_ratings(run_agent(true, fb, ids)["prediction"].to_numpy(), 0.3, seed=1)
    wrong = {**true, "rho": 1.0}
    assert neg_log_likelihood(true, fb, ratings, ids) < neg_log_likelihood(wrong, fb, ratings, ids)
