import numpy as np


class Agent:
    """Two-level learner: general self-belief g and task deviation d.

    Immunization acts only on positive prediction errors:
    rho multiplies the task variance (exception), lam the feedback noise (credibility).
    """
    def __init__(self,params):
        """params: dict with m_g0, s2_g, s2_d, sigma2, rho, lam,
        and optionally cov_update ("inflated", default, or "plain")."""
        self.params = params
        self.mu = np.array([params["m_g0"],0.0])
        self.P= np.diag([params['s2_g'],params['s2_d']])
        self.H= np.array([1.0,1.0]) 
    
    def predict(self):
        """Expected feedback: m_g + m_d."""
        return self.H @ self.mu
    
    def update(self,y):
        """Update beliefs after feedback y and only apply rho and lam
        if the prediction error is positive (positive surprises).

        The means move with the (possibly distorted) gain. With cov_update="plain",
        the stored uncertainty P is updated as by a healthy agent."""
        e= y - self.predict()
        P_use = self.P.copy()
        sigma2_use = self.params["sigma2"]
        if e> 0:
            P_use[1,1] = self.P[1,1] * self.params["rho"]
            sigma2_use = sigma2_use * self.params["lam"]
        PHt= P_use @ self.H
        D= self.H @ PHt + sigma2_use
        K= PHt / D
        self.mu= self.mu + K * e

         # plain or inflated update of the covariance matrix P
        cov_update = self.params.get("cov_update", "inflated")
        if cov_update == "inflated":
            self.P = P_use - np.outer(K, PHt)
        elif cov_update == "plain":
            # as a healthy agent would: real P and real sigma2, no rho or lam
            PHt_plain = self.P @ self.H
            D_plain = self.H @ PHt_plain + self.params["sigma2"]
            K_plain = PHt_plain / D_plain
            self.P = self.P - np.outer(K_plain, PHt_plain)
        else:
            raise ValueError(f"cov_update must be 'inflated' or 'plain', got {cov_update!r}")
    
    def new_task(self):
        """Start a new task: d back to mean 0, variance s2_d, no covariance with g.
        Everything about g is kept."""
        self.mu[1] = 0.0
        self.P[0,1] = 0.0
        self.P[1,0] = 0.0
        self.P[1,1] = self.params['s2_d']
