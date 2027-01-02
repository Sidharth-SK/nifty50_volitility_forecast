import numpy as np #type: ignore
from baselines import ewma

def test_ewma_hand_value():
    out = ewma(np.array([0.01, -0.03]))
    assert np.isclose(out[1], np.sqrt(252 * 0.000148))

def test_ewma_ignores_future():
    r = np.array([0.01, -0.02, 0.005, 0.01])
    changed = r.copy()
    changed[3] = 0.5
    assert np.allclose(ewma(r)[:3], ewma(changed)[:3])

def test_ewma_carries_over_nan():
    out = ewma(np.array([0.01, np.nan, -0.03]))
    assert out[1] == out[0]
    assert np.isclose(out[2], np.sqrt(252 * 0.000148))