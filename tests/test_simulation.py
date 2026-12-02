import numpy as np
from simulation import generate_feedback
world_params = {
    "competence": {"A": 0.0, "B": 2.0},
    "n_trials":   {"A": 10,  "B": 15},
    "noise_sd":   1.0,
}


def test_simulation():
    fb, ids = generate_feedback(world_params, seed=1)
    assert len(fb)==25
    assert len(ids)==25      
    assert fb[ids == "A"].mean() < fb[ids == "B"].mean()   
    assert np.array_equal(fb, generate_feedback(world_params, seed=1)[0])   
    assert not np.array_equal(fb, generate_feedback(world_params, seed=2)[0])   