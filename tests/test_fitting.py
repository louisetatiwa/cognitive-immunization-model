import numpy as np
import pytest
from fitting import unpack, bic

#tests that rho and lambda>1 and variances>0 for any u, and that fixed values pass through
def test_unpack_keeps_parameters_valid():
    """Any u gives rho, lam > 1 and positive variances; fixed values pass through."""
    free = ["s2_d", "sigma_r", "rho", "lam"]
    for u in [np.full(4, -5.0), np.zeros(4), np.full(4, 5.0)]:
        p = unpack(u, free, {"s2_g": 1.0})
        assert p["rho"] > 1 and p["lam"] > 1
        assert p["s2_d"] > 0 and p["sigma_r"] > 0
        assert p["s2_g"] == 1.0

#tests def unpack by hand
def test_unpack_by_hand():
    """u = 0 gives exp(0) = 1 for variances and 1 + 1 = 2 for rho."""
    p = unpack(np.array([0.0, 0.0]), ["s2_d", "rho"], {})
    assert p["s2_d"] == pytest.approx(1.0)
    assert p["rho"] == pytest.approx(2.0)

#tests def bic by hand
def test_bic_by_hand():
    """BIC = 2·(−log L) + k·ln(n)."""
    assert bic(10.0, 2, 26) == pytest.approx(20.0 + 2 * np.log(26))