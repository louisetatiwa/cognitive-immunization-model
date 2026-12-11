def update_gaussian(m,s2,y,sigma2):
    """One Bayesian update of a Gaussian belief after noisy feedback.

    After having multiplied the prior (theta ~ N(m, s2)) by the likelihood (y ~ N(theta, sigma2)), 
    the gaussian of the posterior gives the m_new and s2_new.
    The belief moves by the prediction error (y - m),
    weighted by the gain K = s2 / (s2 + sigma2).

    Parameters
    ----------
    m : Prior mean (current belief about competence).
    s2 : Prior variance (uncertainty about that belief).
    y : Observed feedback.
    sigma2 : Feedback noise variance assumed by the agent.

    Returns
    -------
    m_new : Posterior mean.
    s2_new :Posterior variance = (1 − K)·s2
    """
    K= s2/(s2+sigma2)
    m_new= m+K*(y-m)
    s2_new= (1-K)*s2
    return m_new, s2_new
