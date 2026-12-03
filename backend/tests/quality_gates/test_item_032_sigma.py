"""Quality gates for item [32] Sigma estimates."""
import numpy as np

from app.spc.subgroups import sigma_estimates

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)
SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
TREND = (5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3)


def _by(values, groups=None):
    return {e.method: e.sigma for e in sigma_estimates(values, groups).estimates}


def test_32_1():
    flat = [v for g in SG for v in g]
    d = _by(flat, SG)
    assert abs(d["rbar"] - 1.7197) <= 1e-4 and abs(d["sbar"] - 1.6821) <= 1e-4
    assert abs(d["pooled"] - 1.6060) <= 1e-4 and abs(d["overall"] - 1.8496) <= 1e-4
    r = _by(R)
    assert abs(r["mr"] - 2.2648) <= 1e-4 and abs(r["overall"] - 1.5811) <= 1e-4


def test_32_2():
    assert abs(_by(R)["mr"] - 2.2656) > 1e-4          # the rounded-constant (1.128) answer must not appear
    assert abs(np.mean(np.abs(np.diff(R))) / 1.128 - 2.2656) <= 1e-4    # confirms what 1.128 would have produced


def test_32_3():
    stable = np.random.default_rng(323).normal(0, 1, 400)
    d = _by(stable)
    assert d["mr"] <= d["overall"] * 1.05
    t = _by(TREND)
    assert t["overall"] > 2 * t["mr"]


def test_32_4():
    flat = [v for g in SG for v in g]
    for res in (sigma_estimates(flat, SG), sigma_estimates(R)):
        for e in res.estimates:
            if e.sigma is not None:
                assert np.isfinite(e.sigma)
    assert _by(R)["overall"] == float(np.std(R, ddof=1))      # overall never applies c4


def test_32_5():
    rng = np.random.default_rng(325)
    groups = [rng.standard_normal(5) for _ in range(5000)]
    flat = np.concatenate(groups)
    d = _by(flat, groups)
    assert abs(d["rbar"] - 1) < 0.01 and abs(d["sbar"] - 1) < 0.01
