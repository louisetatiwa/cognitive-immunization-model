import pandas as pd
import numpy as np
from recovery import draw_params, RANGES
from recovery import make_bounds

def test_draw_params_shape():
    df = draw_params(50, seed=0)
    # TODO: assert que df tem 50 linhas
    assert len(df) == 50

def test_draw_params_ranges():
    df = draw_params(1000, seed=0)
    for name, (low, high) in RANGES.items():
        # TODO: assert que todos os valores da coluna name estão entre low e high
        assert (df[name] >= low).all()
        assert (df[name] <= high).all()
    

def test_draw_params_same_seed():
    # TODO: draw_params(10, seed=3) duas vezes → pd.testing.assert_frame_equal(...)
    #a mesma semente dá a mesma tabela
    pd.testing.assert_frame_equal(draw_params(10, seed=3), draw_params(10, seed=3))
    

def test_s2_d_log_uniform():
    df = draw_params(10_000, seed=0)
    # TODO: a fração de s2_d abaixo de 1 deve estar perto de 0.5
    #       (dica: (df["s2_d"] < 1).mean() e um assert com uma margem, por ex. entre 0.47 e 0.53)
    assert 0.47 <= (df["s2_d"] < 1).mean() <= 0.53

def test_make_bounds_rho():
    free = ["s2_d", "sigma_r", "rho", "lam"]
    b = make_bounds(free)
    assert np.isclose(np.exp(b[free.index("rho")][1]) + 1, 20)