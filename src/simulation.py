import numpy as np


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