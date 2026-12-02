import pytest
from agent import Agent
from bayes import update_gaussian


PARAMS = {
    "s2_g": 1.0,
    "s2_d": 1.0,
    "sigma2": 2.0,
    "rho": 1.0,
    "lam": 1.0,
    "m_g0": 0.0,
}

def test_agent_valuesA():
    agent = Agent(PARAMS)
    agent.update(1.0)
    assert agent.mu[0] == pytest.approx(0.25)
    assert agent.mu[1] == pytest.approx(0.25)
    assert agent.P[0, 0] == pytest.approx(0.75)
    assert agent.P[1, 1] == pytest.approx(0.75)
    assert agent.P[0, 1] == pytest.approx(-0.25)
    assert agent.P[1, 0] == pytest.approx(-0.25)
    #B

def test_agent_valuesB():
    agent = Agent(PARAMS)
    agent.update(1.0)
    m_new, s2_new = update_gaussian(0.0, 2.0, 1.0, 2.0)   # m, s² = s_g² + s_d², y, σ²
    assert agent.mu[0] + agent.mu[1] == pytest.approx(m_new)

    #C
def test_agent_valuesC():
    agent = Agent(PARAMS)
    agent.update(1.0)
    agent.update(0.5)
    agent.new_task()
    assert agent.predict() == pytest.approx(agent.mu[0])
    #D

def test_agent_valuesD():
    params = PARAMS.copy()
    params["rho"] = 4.0
    params["lam"] = 4.0
    agent = Agent(params)
    for _ in range(20):
        agent.update(1.0)
    assert agent.P[0, 0] > 0
    assert agent.P[1, 1] > 0