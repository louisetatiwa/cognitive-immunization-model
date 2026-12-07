import numpy as np
from simulation import generate_feedback, run_agent, simulate
from likelihood import generate_ratings, neg_log_likelihood



world_params = {
    "competence": {"A": 0.0, "B": 2.0},
    "n_trials":   {"A": 10,  "B": 15},
    "noise_sd":   1.0,
}

# healthy agent; the keys must match the ones your Agent class reads
healthy = {"m_g0": 0.0, "s2_g": 0.5, "s2_d": 0.5, "sigma2": 1.0, "rho": 1.0, "lam": 1.0}


def test_simulation():
    fb, ids = generate_feedback(world_params, seed=1)
    assert len(fb)==25
    assert len(ids)==25      
    assert fb[ids == "A"].mean() < fb[ids == "B"].mean()   
    assert np.array_equal(fb, generate_feedback(world_params, seed=1)[0])   
    assert not np.array_equal(fb, generate_feedback(world_params, seed=2)[0])   

def test_one_row_per_trial_plus_C():
    fb, ids = generate_feedback(world_params, seed=1)
    df = run_agent(healthy, fb, ids)
    assert len(df) == len(fb) + 1

def test_C_row_is_pure_general_belief():
    df = simulate(healthy, world_params, seed=1)
    c = df.iloc[-1]                      # last row
    assert c["task"] == "C"
    assert np.isnan(c["feedback"])
    assert np.isclose(c["d_mean"], 0.0)
    assert np.isclose(c["prediction"], c["g_mean"])

def test_new_task_does_not_change_g():
    df = simulate(healthy, world_params, seed=1)
    last_B = df[df["task"] == "B"].iloc[-1]
    c = df.iloc[-1]
    assert np.isclose(last_B["g_mean"], c["g_mean"])

def test_healthy_agent_learns_from_good_feedback():
    df = simulate(healthy, world_params, seed=1)
    last_A = df[df["task"] == "A"].iloc[-1]
    last_B = df[df["task"] == "B"].iloc[-1]
    assert last_B["g_mean"] > last_A["g_mean"]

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