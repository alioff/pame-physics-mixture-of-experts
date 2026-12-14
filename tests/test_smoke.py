import numpy as np


def test_skempton_and_abrams_priors():
    ll = np.array([30.0, 50.0, 70.0])
    cc = 0.007 * (ll - 10.0)
    assert np.all(np.diff(cc) > 0)
    wc = np.array([0.35, 0.45, 0.55])
    strength = 15.0 * np.power(wc, -1.5)
    assert np.all(np.diff(strength) < 0)
