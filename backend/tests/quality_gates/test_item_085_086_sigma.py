"""Quality gates for items [85] Within sigma and [86] Overall sigma."""
import numpy as np
import pytest

from app.errors import InsufficientData
from app.spc import constants
from app.spc.capability import overall_sigma, within_sigma
from app.spc.subgroups import sigma_estimates
from tests.quality_gates._cap import ALL20, R10, SG


def test_85_1():
    est = {e.method: e.sigma for e in sigma_estimates(ALL20, SG).estimates}
    assert abs(est["rbar"] - 1.7197) <= 1e-4 and abs(est["sbar"] - 1.6821) <= 1e-4 and abs(est["pooled"] - 1.6060) <= 1e-4
    w = within_sigma(ALL20, SG)
    assert w.method == "rbar" and abs(w.sigma - 1.7197) <= 1e-4
    i = within_sigma(R10)
    assert i.method == "mr" and abs(i.sigma - 2.2648) <= 1e-4


def test_85_2():
    rng = np.random.default_rng(852)
    for n in range(2, 9):
        g = [rng.normal(0, 1, n) for _ in range(6)]
        assert within_sigma(np.concatenate(g), g).method == "rbar"
    for n in (9, 10, 12):
        g = [rng.normal(0, 1, n) for _ in range(6)]
        assert within_sigma(np.concatenate(g), g).method == "sbar"
    g = [rng.normal(0, 1, n) for n in (4, 5, 6, 5)]
    assert within_sigma(np.concatenate(g), g).method == "pooled"
    g = [np.array([v]) for v in rng.normal(0, 1, 12)]
    assert within_sigma(np.concatenate(g), g).method == "mr"


def test_85_3():
    est = {e.method: e.sigma for e in sigma_estimates(ALL20, SG).estimates}
    w = within_sigma(ALL20, SG)
    assert w.sigma == est["rbar"]
    assert within_sigma(R10).sigma == {e.method: e.sigma for e in sigma_estimates(R10).estimates}["mr"]


def test_85_4():
    assert abs(within_sigma(R10).sigma - 2.2656) > 1e-4


def test_85_5():
    g = [np.array([5.0, 5.0, 5.0]) for _ in range(5)]
    assert within_sigma(np.concatenate(g), g).sigma == 0.0


def test_86_1():
    x = np.array(ALL20, float)
    assert abs(x.mean() - 13.5) <= 1e-4 and abs(((x - 13.5) ** 2).sum() - 65) <= 1e-9
    s, df = overall_sigma(ALL20)
    assert abs(s ** 2 - 3.4211) <= 1e-4 and abs(s - 1.8496) <= 1e-4 and df == 19
    assert abs(s / 1.7197 - 1.0755) <= 1e-4 and abs(sigma_estimates(ALL20, SG).overall_over_within - 1.0755) <= 1e-4


def test_86_2():
    plain, _ = overall_sigma(ALL20)
    unb, _ = overall_sigma(ALL20, unbiased=True)
    assert plain == float(np.std(ALL20, ddof=1)) and abs(unb - plain / constants.c4_exact(20)) <= 1e-12


def test_86_3():
    rng = np.random.default_rng(863)
    for _ in range(100):
        x = rng.normal(0, 3, 30)
        assert abs(overall_sigma(x)[0] - np.std(x, ddof=1)) <= 1e-12


def test_86_4():
    # the ratio is computed from one window by sigma_estimates (overall and within share the same values); a single reading has no ratio
    with pytest.raises(InsufficientData):
        overall_sigma([1.0])
    assert sigma_estimates(ALL20, SG).overall_over_within is not None


def test_86_5():
    rng = np.random.default_rng(865)
    g = [rng.normal(0, 1, 5) for _ in range(30)]
    r = sigma_estimates(np.concatenate(g), g).overall_over_within
    assert r is not None and r > 0
