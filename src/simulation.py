import numpy as np
import pandas as pd
from agent import Agent 
from scipy.stats import norm




def generate_feedback(world_params, seed):
    """Generate the feedback sequence of the experiment (the 'world').

    Parameters
    ----------
    world_params : dict
        True competence and number of trials per task, and feedback noise SD.
    seed : int
        Seed for the random number generator (same seed -> same feedback).

    Returns
    -------
    feedback : np.ndarray
        One feedback value y per trial.
    task_ids : np.ndarray
        Task label of each trial, same length as feedback.

    Optional: world_params["probes_after"] = {"B": [3, 6, ...]} inserts a
    generalization probe (feedback NaN, task label "probe") after those trials.
    """

    rng = np.random.default_rng(seed)
    probes_after = world_params.get("probes_after", {})

    feedback_parts = []   
    label_parts = []
    for task in ["A", "B"]:
        values = rng.normal(loc=world_params["competence"][task],
                            scale=world_params["noise_sd"],
                            size=world_params["n_trials"][task])
        for k, y in enumerate(values, start=1):      
            feedback_parts.append(y)
            label_parts.append(task)
            if k in probes_after.get(task, []):      
                feedback_parts.append(np.nan)
                label_parts.append("probe")

    return np.array(feedback_parts), np.array(label_parts)




def run_agent(agent_params, feedback, task_ids):
    """Run one agent through a given feedback sequence, then one transfer prediction (Task C).

    Parameters
    ----------
    agent_params : dict
        Parameters of ONE agent (healthy, exception-biased or credibility-discounting
        are separate calls with different parameters).
    feedback : np.ndarray
        Feedback value y on each trial (from generate_feedback).
    task_ids : np.ndarray
        Task label of each trial. A change of label triggers agent.new_task().

    Returns
    -------
    pd.DataFrame
        One row per trial plus one row for Task C.
        Columns: task, trial, feedback, prediction, g_mean, g_var, d_mean, d_var.
        The prediction is recorded before the update; g and d after it.

        Probe rows record the current mean of g (prediction for a new task),
    without updating and without starting a new task.
    """
    agent = Agent(agent_params)
    rows = []
    previous_task = None

    for i in range(len(feedback)):
        y = feedback[i]
        task = task_ids[i]

        # generalization probe: prediction for a new task = current mean of g.
        # No update, no new_task (the agent stays in the current task).
        if task == "probe":
            rows.append({"task": "probe", "trial": i, "feedback": np.nan,
                         "prediction": agent.mu[0], "g_mean": agent.mu[0],
                         "g_var": agent.P[0, 0], "d_mean": agent.mu[1],
                         "d_var": agent.P[1, 1]})
            continue     

        if task != previous_task:
            agent.new_task()

        prediction = agent.predict()
        agent.update(y)
        g_mean = agent.mu[0]
        g_var = agent.P[0, 0]
        d_mean = agent.mu[1]
        d_var = agent.P[1, 1]
        rows.append({"task": task, "trial": i, "feedback": y,
                     "prediction": prediction, "g_mean": g_mean,
                     "g_var": g_var, "d_mean": d_mean, "d_var": d_var})
        previous_task = task

    # Task C: transfer test, one prediction, no feedback
    agent.new_task()
    """Start a new task: reset d (mean 0, variance s2_d, no covariance with g); keep g."""
    prediction = agent.predict()
    g_mean = agent.mu[0]
    g_var = agent.P[0, 0]
    d_mean = agent.mu[1]
    d_var = agent.P[1, 1]
    rows.append({"task": "C", "trial": len(feedback), "feedback": np.nan,
                 "prediction": prediction, "g_mean": g_mean,
                 "g_var": g_var, "d_mean": d_mean, "d_var": d_var})

    df = pd.DataFrame(rows)
    return df


def simulate(agent_params, world_params, seed):
    """Generate the feedback for one seed and run one agent through it (returns run_agent's DataFrame)."""
    feedback, task_ids = generate_feedback(world_params, seed)
    return run_agent(agent_params, feedback, task_ids)


