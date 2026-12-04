import numpy as np
import pandas as pd
from agent import Agent 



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
    """

    # 1. make the rng from the seed
    rng = np.random.default_rng(seed)

    feedback_parts = []   # will hold one array per task
    label_parts = []
    # 2. for each task (A, then B):
    for task in ["A", "B"]:
        feedback_parts.append(
            rng.normal(loc= world_params["competence"][task], scale= world_params["noise_sd"], size= world_params["n_trials"][task])
        )
    #       draw n_trials feedback values around that task's competence
        label_parts.append(np.full(world_params["n_trials"][task], task))
    #       make n_trials labels for that task


    # 3. glue the pieces together and return both arrays
    feedback = np.concatenate(feedback_parts)
    task_ids = np.concatenate(label_parts)

    return feedback, task_ids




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
    """
    agent = Agent(agent_params)
    rows = []
    previous_task = None

    for i in range(len(feedback)):
        y = feedback[i]
        task = task_ids[i]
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
    feedback, task_ids = generate_feedback(world_params, seed)
    return run_agent(agent_params, feedback, task_ids)

def outcome_measures(df):
    """Compute the two outcome measures of the Phase 4 experiment from one run_agent table.

    Returns a dict with:
    task_learning  = prediction at the end of Task B minus prediction at the start of Task B
    generalization = prediction on Task C minus prediction at the start of Task B
    """
    b = df[df["task"] == "B"]
    start_b = b["prediction"].iloc[0]
    end_b = b["prediction"].iloc[-1]
    c = df[df["task"] == "C"]["prediction"].iloc[0]
    return {"task_learning": end_b - start_b, "generalization": c - start_b}