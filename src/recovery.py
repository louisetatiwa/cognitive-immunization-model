import numpy as np
import pandas as pd

# faixas da entrada 9 do limitations
RANGES = {
    "rho":     (1.0, 6.0),    # uniforme
    "lam":     (1.0, 6.0),    # uniforme
    "s2_d":    (0.25, 4.0),   # log-uniforme
    "sigma_r": (0.2, 1.0),    # uniforme
}

def draw_params(n, seed):
    """Sorteia n conjuntos de parâmetros verdadeiros.
    Devolve um DataFrame com n linhas e uma coluna por parâmetro."""
    rng = np.random.default_rng(seed)
    # TODO: rho, lam e sigma_r -> rng.uniform(baixo, alto, n)

    rho = rng.uniform(RANGES["rho"][0], RANGES["rho"][1], n)
    lam = rng.uniform(RANGES["lam"][0], RANGES["lam"][1], n)
    sigma_r = rng.uniform(RANGES["sigma_r"][0], RANGES["sigma_r"][1], n)    

    # TODO: s2_d -> log-uniforme

    s2_d= np.exp(rng.uniform(np.log(RANGES["s2_d"][0]), np.log(RANGES["s2_d"][1]), n))

    # TODO: juntar tudo num pd.DataFrame

    return pd.DataFrame({"rho": rho, "lam": lam, "s2_d": s2_d, "sigma_r": sigma_r})

UPPER = {"rho": 20, "lam": 20, "s2_d": 50, "sigma_r": None}

def make_bounds(free):
    """Upper bounds (natural scale, UPPER) converted to the u scale, in the order of free."""
    bounds = []
    for name in free:
        # TODO: se UPPER[name] for None  → (None, None)
        if UPPER[name] is None:
            bounds.append((None, None))

        # TODO: se name for "rho" ou "lam" → (None, np.log(UPPER[name] - 1))
        
        elif name in ("rho", "lam"):
            bounds.append((None, np.log(UPPER[name] - 1)))

        # TODO: se não (variâncias)         → (None, np.log(UPPER[name]))

        else:
            bounds.append((None, np.log(UPPER[name])))
    return bounds

    