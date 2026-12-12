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

#tests if the 25 feedbacks with 25 labels are generated correctly, 
# and if the mean of the feedbacks for A are lower than for B, 
#and if the feedbacks are reproducible with the same seed
def test_simulation():
    fb, ids = generate_feedback(world_params, seed=1)
    assert len(fb)==25
    assert len(ids)==25      
    assert fb[ids == "A"].mean() < fb[ids == "B"].mean()   
    assert np.array_equal(fb, generate_feedback(world_params, seed=1)[0])   
    assert not np.array_equal(fb, generate_feedback(world_params, seed=2)[0])   

#tests if the agent returns one line per trial plus one line for task C, 
def test_one_row_per_trial_plus_C():
    fb, ids = generate_feedback(world_params, seed=1)
    df = run_agent(healthy, fb, ids)
    assert len(df) == len(fb) + 1

#tests if the last row corresponds to task C, with no feedback, 
# and if the prediction equals the current mean of g
def test_C_row_is_pure_general_belief():
    df = simulate(healthy, world_params, seed=1)
    c = df.iloc[-1]                      
    assert c["task"] == "C"
    assert np.isnan(c["feedback"])
    assert np.isclose(c["d_mean"], 0.0)
    assert np.isclose(c["prediction"], c["g_mean"])

#tests if the g in the C task is the same as the g at the end of B
def test_new_task_does_not_change_g():
    df = simulate(healthy, world_params, seed=1)
    last_B = df[df["task"] == "B"].iloc[-1]
    c = df.iloc[-1]
    assert np.isclose(last_B["g_mean"], c["g_mean"])

#tests if the healthy agent learns from good feedback,
#which means that the mean of g after task B is higher than after task A
def test_healthy_agent_learns_from_good_feedback():
    df = simulate(healthy, world_params, seed=1)
    last_A = df[df["task"] == "A"].iloc[-1]
    last_B = df[df["task"] == "B"].iloc[-1]
    assert last_B["g_mean"] > last_A["g_mean"]
