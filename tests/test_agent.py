import pytest
from agent import Agent
from bayes import update_gaussian
from credit_assignment import credit_assignment



PARAMS = {"m_g0": 0.0, "s2_g": 1.0, 
          "s2_d": 1.0, "sigma2": 2.0, 
          "rho": 1.0, "lam": 1.0,}


#tests results calculated by hand
def test_one_update_by_hand():
    agent = Agent(PARAMS)
    agent.update(1.0)
    assert agent.mu[0] == pytest.approx(0.25)
    assert agent.mu[1] == pytest.approx(0.25)
    assert agent.P[0, 0] == pytest.approx(0.75)
    assert agent.P[1, 1] == pytest.approx(0.75)
    assert agent.P[0, 1] == pytest.approx(-0.25)
    assert agent.P[1, 0] == pytest.approx(-0.25)

#tests that (g+d) is updated correctly, according to phase 1
#with s² = s_g² + s_d²
def test_sum_matches_phase1():
    agent = Agent(PARAMS)
    agent.update(1.0)
    m_new, s2_new = update_gaussian(0.0, 2.0, 1.0, 2.0)   # m, s² = s_g² + s_d², y, σ²
    assert agent.mu[0] + agent.mu[1] == pytest.approx(m_new)

#tests that after new_task(), the agent's prediction 
# is equal to the global mean
def test_new_task_predicts_mg():
    agent = Agent(PARAMS)
    agent.update(1.0)
    agent.update(0.5)
    agent.new_task()
    assert agent.predict() == pytest.approx(agent.mu[0])

#tests if 
def test_agent_valuesD():
    params = PARAMS.copy()
    params["rho"] = 4.0
    params["lam"] = 4.0
    agent = Agent(params)
    for _ in range(20):
        agent.update(1.0)
    assert agent.P[0, 0] > 0
    assert agent.P[1, 1] > 0

#First update on a fresh task: the matrix agent (Phase 3) must give
# exactly the closed-form split derived on paper (Phase 2).
def test_agent_matches_credit_assignment():
    params = {"m_g0": 0.5, "s2_g": 4.0, "s2_d": 1.0, "sigma2": 5.0,
              "rho": 1.0, "lam": 1.0}
    y = 1.5

    agent = Agent(params)
    agent.update(y)
    r = credit_assignment(m_g=0.5, s2_g=4.0, s2_d=1.0, sigma2=5.0, y=y)

    assert agent.mu[0] == pytest.approx(r["m_g_new"])
    assert agent.mu[1] == pytest.approx(r["m_d_new"])
    assert agent.P[0, 0] == pytest.approx(r["s2_g_new"])
    assert agent.P[1, 1] == pytest.approx(r["s2_d_new"])
    assert agent.P[0, 1] == pytest.approx(r["cov_gd_new"])