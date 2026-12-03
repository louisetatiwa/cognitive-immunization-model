import numpy as np
from simulation import generate_feedback, run_agent, simulate



world_params = {
    "competence": {"A": 0.0, "B": 2.0},
    "n_trials":   {"A": 10,  "B": 15},
    "noise_sd":   1.0,
}

# healthy agent; the keys must match the ones your Agent class reads
healthy = {"m_g": 0.0, "s2_g": 0.5, "s2_d": 0.5, "sigma2": 1.0, "rho": 1.0, "lam": 1.0}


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