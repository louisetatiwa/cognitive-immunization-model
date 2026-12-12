import numpy as np
import pandas as pd
from simulation import generate_feedback, run_agent, simulate
from scipy.stats import norm

def generate_ratings(predictions,sigma_r,seed):
    rng = np.random.default_rng([seed, 1])
    noise = rng.normal(loc=0.0, scale=sigma_r, size=len(predictions))
    ratings= predictions + noise
    return ratings


def neg_log_likelihood(params, feedback, ratings, task_ids):
    # 1. run the agent on the participant's feedback and get its predictions
    df= run_agent(params,feedback,task_ids)
    predictions= []
    for i in range(len(df)):
        predictions.append(df.loc[i,'prediction'])
    # 2. T = number of ratings, sigma_r from params
    T= len(ratings)
    # 3. first term:  (T/2) * log(2 * pi * sigma_r^2)
    first= (T/2) * np.log(2 * np.pi * params['sigma_r']**2)
    # 4. second term: sum of squared errors / (2 * sigma_r^2)
    second= np.sum((ratings - predictions)**2) / (2 * params['sigma_r']**2)
    # 5. return first term + second term
    return first + second

