import numpy as np
from simulation import generate_feedback, run_agent
from likelihood import generate_ratings, neg_log_likelihood

world_params = {
    "competence": {"A": 0.0, "B": 2.0},
    "n_trials":   {"A": 10,  "B": 15},
    "noise_sd":   1.0,
}

healthy = {"m_g0": 0.0, "s2_g": 0.5, "s2_d": 0.5, "sigma2": 1.0, "rho": 1.0, "lam": 1.0}

#tests if the same seed, gives the same answer
def test_ratings_reproducible_and_noisy():
    preds = np.zeros(26)
    r1 = generate_ratings(preds, sigma_r=0.5, seed=1)
    r2 = generate_ratings(preds, sigma_r=0.5, seed=1)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1, preds)

#tests if neg_log_likelihood matches the formula written by hand
def test_nll_matches_formula():
    fb, ids = generate_feedback(world_params, seed=1)
    params = {**healthy, "sigma_r": 0.5}
    preds = run_agent(params, fb, ids)["prediction"].to_numpy()
    ratings = generate_ratings(preds, 0.5, seed=1)
    by_hand = 0.5 * len(ratings) * np.log(2 * np.pi * 0.5**2) + np.sum((ratings - preds) ** 2) / (2 * 0.5**2)
    assert np.isclose(neg_log_likelihood(params, fb, ratings, ids), by_hand)

#tests if the true parameters fit better than wrong ones
#with rho=4, -log L with true parameters has to be smaller than with rho=1
def test_true_params_fit_better_than_wrong_ones():
    fb, ids = generate_feedback(world_params, seed=1)
    true = {**healthy, "rho": 4.0, "sigma_r": 0.3}
    ratings = generate_ratings(run_agent(true, fb, ids)["prediction"].to_numpy(), 0.3, seed=1)
    wrong = {**true, "rho": 1.0}
    assert neg_log_likelihood(true, fb, ratings, ids) < neg_log_likelihood(wrong, fb, ratings, ids)
