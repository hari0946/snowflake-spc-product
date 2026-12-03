"""Quality gates for items [103] Percentile method, [104] Box-Cox, [105] Johnson."""
import math

import numpy as np
import pytest
from scipy import stats

from app.errors import InsufficientData
from app.spc.capability import (box_cox, box_cox_inverse, box_cox_transformation, johnson_inverse, johnson_transform,
                                johnson_transformation, percentile_method_non_normal as pm)
from tests.quality_gates._cap import ALL20, LSL, USL

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]


def test_103_1():
    ql, med, qh = (float(np.quantile(ALL20, q, method="linear")) for q in (0.00135, 0.5, 0.99865))
    assert abs(ql - 10.0257) <= 1e-3 and abs(med - 13.5) <= 1e-9 and abs(qh - 16.9743) <= 1e-3 and abs(19 * 0.00135 + 1 - 1.02565) <= 1e-9
    assert abs((USL - LSL) / (qh - ql) - 11 / 6.9486) <= 1e-3 and abs(11 / 6.9486 - 1.5830) <= 1e-3
    with pytest.raises(InsufficientData):                                  # the product only allows the empirical method from n = 1000
        pm(ALL20, LSL, USL, "empirical")
    big = np.random.default_rng(1031).normal(13.5, 2, 1500)
    r = pm(big, LSL, USL, "empirical")
    assert abs(r["q_low"] - np.quantile(big, 0.00135)) <= 1e-12 and abs(r["pp"] - (USL - LSL) / (r["q_high"] - r["q_low"])) <= 1e-12


def test_103_2():
    x = np.random.default_rng(1032).lognormal(2.0, 0.25, 5000)
    lsl, usl = 4.0, 14.0
    ql, qh = stats.lognorm.ppf([0.00135, 0.99865], 0.25, scale=math.exp(2.0))
    r = pm(x, lsl, usl, "fitted")
    assert r["distribution"] == "lognorm" and abs(r["pp"] - (usl - lsl) / (qh - ql)) / ((usl - lsl) / (qh - ql)) < 0.03


def test_103_3():
    x = np.random.default_rng(1033).lognormal(2.0, 0.4, 500)
    r = pm(x, 3.0, 20.0, "fitted", distribution="lognorm")
    p = stats.lognorm.fit(x, floc=0)
    assert abs(r["q_high"] - stats.lognorm.ppf(0.99865, *p)) <= 1e-9 and abs(r["median"] - stats.lognorm.ppf(0.5, *p)) <= 1e-9


def test_103_4():
    x = np.random.default_rng(1034).normal(50, 2, 400)
    r = pm(x, 40.0, 60.0, "fitted", distribution="norm")
    pp_normal = 20.0 / (6 * x.std(ddof=1))
    assert abs(r["pp"] - pp_normal) / pp_normal < 0.03


def test_103_5():
    rng = np.random.default_rng(1035)
    hit_norm = sum(pm(rng.normal(50, 2, 300), 40.0, 60.0, "fitted")["distribution"] == "norm" for _ in range(100))
    hit_logn = sum(pm(rng.lognormal(1.0, 0.8, 500), 0.1, 50.0, "fitted")["distribution"] == "lognorm" for _ in range(100))
    assert hit_norm >= 55 and hit_logn >= 90        # normal vs gamma/Weibull is a near tie by AIC; lognormal is clear


def test_104_1():
    r = box_cox_transformation(R2, min_n=9)
    assert abs(r["lambda_hat"] - (-2.9300)) <= 1e-3 and abs(r["llf"] - (-6.5436)) <= 1e-3 and abs(r["llf_at_zero"] - (-8.1094)) <= 1e-3
    assert abs(r["ci_lower"] - (-6.76)) <= 1e-2 and abs(r["ci_upper"] - 0.30) <= 1e-2
    y = box_cox(np.array([20.0, 10.0]), r["lambda_hat"])
    assert abs(y[0] - 0.3412) <= 1e-3 and abs(y[1] - 0.3409) <= 1e-3


def test_104_2():
    assert abs(box_cox_transformation(R2, min_n=9)["lambda_hat"] - stats.boxcox(np.array(R2, float))[1]) <= 1e-3


def test_104_3():
    x = np.array([1.0, 2.0, 7.0])
    assert np.array_equal(box_cox(x, 0), np.log(x)) and np.allclose(box_cox(x, 1), x - 1)


def test_104_4():
    x = np.random.default_rng(1044).lognormal(1, 0.5, 100)
    for lam in (-1.5, 0.0, 0.5, 1.0, 2.0):
        assert np.max(np.abs(box_cox_inverse(box_cox(x, lam), lam) - x)) <= 1e-9


def test_104_5():
    x = np.random.default_rng(1045).lognormal(1, 0.8, 200)
    lam = box_cox_transformation(x)["lambda_hat"]
    ax = stats.anderson(x, "norm").statistic
    ay = stats.anderson(box_cox(x, lam), "norm").statistic
    assert ay < ax


def test_105_1():
    f = ("SU", -0.5, 1.2, 10.0, 2.0)
    z = johnson_transform([20.0, 12.0, 8.0, 19.0], *f)
    assert abs(z[0] - 2.2749) <= 1e-3 and abs(z[1] - 0.5576) <= 1e-3 and abs(z[2] - (-1.5576)) <= 1e-3
    assert abs(z[3] - (-0.5 + 1.2 * math.asinh(4.5))) <= 1e-12


def test_105_2():
    x = np.array([10.5, 11.0, 12.0, 15.0, 19.0])
    for f in (("SU", -0.5, 1.2, 10.0, 2.0), ("SL", 0.3, 1.1, 10.0, 1.0), ("SB", 0.2, 0.9, 10.0, 12.0)):
        assert np.max(np.abs(johnson_inverse(johnson_transform(x, *f), *f) - x)) <= 1e-9


def _gen(fam, rng, n=500):
    z = rng.standard_normal(n)
    if fam == "SU":
        return 10.0 + 2.0 * np.sinh((z + 0.5) / 1.2)
    if fam == "SL":
        return 5.0 + np.exp((z - 0.3) / 0.8)
    return 10.0 + 12.0 / (1.0 + np.exp(-(z - 0.2) / 0.7))


def test_105_3():
    rng = np.random.default_rng(1053)
    for fam in ("SU", "SL", "SB"):
        ok = 0
        for _ in range(100):
            try:
                ok += johnson_transformation(_gen(fam, rng))["family"] == fam
            except Exception:
                pass
        assert ok >= 80, (fam, ok)


def test_105_4():
    rng = np.random.default_rng(1054)
    for fam in ("SU", "SB"):
        r = johnson_transformation(_gen(fam, rng))
        assert r["ad_p"] > 0.10


def test_105_5():
    f = ("SB", 0.2, 0.9, 10.0, 12.0)
    z = johnson_transform([10.0, 22.0, 15.0], *f)
    assert math.isnan(z[0]) and math.isnan(z[1]) and not math.isnan(z[2])          # on the support boundary: not transformable (NaN)
