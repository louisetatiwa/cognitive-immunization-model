import numpy as np
from agent import Agent

PARAMS = {"m_g0": 0.0, "s2_g": 1.0, "s2_d": 1.0, "sigma2": 1.0,
          "rho": 4.0, "lam": 1.0, "cov_update": "plain"}


def test_plain_P_does_not_depend_on_sign():
    # the fix itself: a tiny positive or negative surprise leaves the same P
    a_pos = Agent(PARAMS); a_pos.update(0.001)
    a_neg = Agent(PARAMS); a_neg.update(-0.001)
    assert np.allclose(a_pos.P, a_neg.P)


def test_plain_P_equals_healthy_P():
    # the stored uncertainty is exactly the healthy agent's
    healthy = {**PARAMS, "rho": 1.0, "lam": 1.0}
    a = Agent(PARAMS); a.update(0.001)
    h = Agent(healthy); h.update(0.001)
    assert np.allclose(a.P, h.P)


def test_plain_still_moves_mean_with_distorted_gain():
    # rho still acts: K = (1/6, 4/6), so with e = 1 the means are (1/6, 4/6)
    a = Agent(PARAMS); a.update(1.0)
    assert np.allclose(a.mu, [1/6, 4/6])


def test_inflated_is_default():
    # without the key, the old behaviour: stored d variance 4/3
    p = {k: v for k, v in PARAMS.items() if k != "cov_update"}
    a = Agent(p); a.update(0.001)
    assert np.isclose(a.P[1, 1], 4/3)