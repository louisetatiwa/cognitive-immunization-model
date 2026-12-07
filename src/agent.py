import numpy as np


class Agent:
    def __init__(self,params):
        self.params = params
        self.mu = np.array([params["m_g0"],0.0])
        self.P= np.diag([params['s2_g'],params['s2_d']])
        self.H= np.array([1.0,1.0]) 
    
    def predict(self):
        return self.H @ self.mu
    
    def update(self,y):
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
         # 2. how the stored uncertainty is updated
        cov_update = self.params.get("cov_update", "inflated")
        if cov_update == "inflated":
            # from the inflated P: part of the inflation stays in self.P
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
        self.mu[1] = 0.0
        self.P[0,1] = 0.0
        self.P[1,0] = 0.0
        self.P[1,1] = self.params['s2_d']
